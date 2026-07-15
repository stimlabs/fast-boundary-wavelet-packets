#include "transform.hpp"
#include "sparse_math.hpp"
#include "wavelet.hpp"
#include "stable_test_util.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace st = fbwp::stable;
namespace ft = fbwp::test;
using ScalarType = torch::headeronly::ScalarType;

static constexpr double TOL = 1e-7;

// --- block_diag_repeat tests ---

static void test_block_diag_repeat_identity() {
    int64_t const M = 4;
    auto eye = st::to_sparse(ft::eye(M, ScalarType::Double));

    auto result = block_diag_repeat(eye, 3);
    assert(ft::is_sparse(result));
    assert(result.size(0) == 12);
    assert(result.size(1) == 12);

    auto dense = st::to_dense(result);
    auto expected = ft::eye(12, ScalarType::Double);
    auto diff = ft::max_abs_diff(dense, expected);
    assert(diff < TOL);
    std::cout << "  test_block_diag_repeat_identity passed." << std::endl;
}

static void test_block_diag_repeat_values() {
    // 2x2 block: [[1, 2], [3, 4]]
    auto block = st::to_sparse(ft::tensor2d(2, 2, {1.0, 2.0, 3.0, 4.0}, ScalarType::Double));

    auto result = st::to_dense(block_diag_repeat(block, 2));
    auto expected = ft::tensor2d(4, 4, {
        1.0, 2.0, 0.0, 0.0,
        3.0, 4.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 2.0,
        0.0, 0.0, 3.0, 4.0}, ScalarType::Double);

    auto diff = ft::max_abs_diff(result, expected);
    assert(diff < TOL);
    std::cout << "  test_block_diag_repeat_values passed." << std::endl;
}

static void test_block_diag_repeat_single() {
    auto block = st::to_sparse(ft::tensor2d(2, 2, {1.0, 2.0, 3.0, 4.0}, ScalarType::Double));

    auto result = st::to_dense(block_diag_repeat(block, 1));
    auto expected = st::to_dense(block);

    auto diff = ft::max_abs_diff(result, expected);
    assert(diff < TOL);
    std::cout << "  test_block_diag_repeat_single passed." << std::endl;
}

// --- compute_max_level tests ---

static void test_compute_max_level() {
    // haar: dec_len = 2
    assert(compute_max_level(8, 2) == 3);   // 8/1>=2, 8/2>=2, 8/4>=2, 8/8<2 → L=3
    assert(compute_max_level(16, 2) == 4);
    assert(compute_max_level(3, 2) == 0);    // 3 is odd → L=0

    // db2: dec_len = 4
    assert(compute_max_level(16, 4) == 3);   // 16/1>=4, 16/2>=4, 16/4>=4, 16/8<4 → L=3
    assert(compute_max_level(8, 4) == 2);    // 8/1>=4, 8/2>=4, 8/4<4 → L=2

    // db3: dec_len = 6
    assert(compute_max_level(16, 6) == 2);   // 16/1>=6, 16/2>=6, 16/4<6 → L=2
    assert(compute_max_level(32, 6) == 3);   // 32/1>=6, 32/2>=6, 32/4>=6, 32/8<6 → L=3

    std::cout << "  test_compute_max_level passed." << std::endl;
}

// --- Output shape tests ---

static void test_shapes_1d() {
    int64_t const N = 16;
    int64_t const L = 3;

    // Unbatched: [N] → [L, N]
    {
        auto signal = ft::make_signal({N}, 101);

        auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, L);
        assert(fwd.dim() == 2);
        assert(fwd.size(0) == L);
        assert(fwd.size(1) == N);

        auto leaf = st::select(fwd, 0, L - 1);  // [N]
        assert(leaf.dim() == 1);
        auto rec = wavelet_packet_inverse_1d(leaf, make_wavelet("haar"), -1, L);
        assert(rec.dim() == 1);
        assert(rec.size(0) == N);
    }

    // Batched: [batch, N] → [batch, L, N]
    {
        int64_t const B = 5;
        auto signal = ft::make_signal({B, N}, 102);

        auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, L);
        assert(fwd.dim() == 3);
        assert(fwd.size(0) == B);
        assert(fwd.size(1) == L);
        assert(fwd.size(2) == N);

        auto leaf = st::select(fwd, 1, L - 1);  // [batch, N]
        assert(leaf.dim() == 2);
        assert(leaf.size(0) == B);
        auto rec = wavelet_packet_inverse_1d(leaf, make_wavelet("haar"), -1, L);
        assert(rec.dim() == 2);
        assert(rec.size(0) == B);
        assert(rec.size(1) == N);
    }

    // Multi-batch: [B1, B2, N] → [B1, B2, L, N]
    {
        int64_t const B1 = 3, B2 = 4;
        auto signal = ft::make_signal({B1, B2, N}, 103);

        auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, L);
        assert(fwd.dim() == 4);
        assert(fwd.size(0) == B1);
        assert(fwd.size(1) == B2);
        assert(fwd.size(2) == L);
        assert(fwd.size(3) == N);

        auto leaf = st::select(fwd, 2, L - 1);  // [B1, B2, N]
        assert(leaf.dim() == 3);
        auto rec = wavelet_packet_inverse_1d(leaf, make_wavelet("haar"), -1, L);
        assert(rec.dim() == 3);
        assert(rec.sizes().equals(signal.sizes()));

        auto diff = ft::max_abs_diff(rec, signal);
        assert(diff < TOL);
    }

    std::cout << "  test_shapes_1d passed." << std::endl;
}

// --- Auto max_level tests ---

static void test_auto_max_level() {
    int64_t const N = 16;

    // Auto-compute should give L=4 for haar with N=16
    auto signal = ft::make_signal({N}, 201);
    auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("haar"));
    assert(fwd.dim() == 2);
    assert(fwd.size(0) == 4);  // compute_max_level(16, 2) == 4
    assert(fwd.size(1) == N);

    // Inverse with auto max_level
    auto leaf = st::select(fwd, 0, 3);  // leaf level
    auto rec = wavelet_packet_inverse_1d(leaf, make_wavelet("haar"));
    auto diff = ft::max_abs_diff(rec, signal);
    assert(diff < TOL);

    std::cout << "  test_auto_max_level passed." << std::endl;
}

// --- Dim selection tests ---

static void test_dim_selection_2d() {
    // [N, C] with dim=0: transform along N → [L, N, C]
    int64_t const N = 16, C = 3, L = 3;

    auto signal = ft::make_signal({N, C}, 301);

    auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("haar"), 0, L);
    assert(fwd.dim() == 3);
    assert(fwd.size(0) == L);
    assert(fwd.size(1) == N);
    assert(fwd.size(2) == C);

    // Each channel should match independent 1-D transform
    for (int64_t c = 0; c < C; ++c) {
        auto signal_c = st::select(signal, 1, c);  // [N]
        auto fwd_c = wavelet_packet_forward_1d(signal_c, make_wavelet("haar"), -1, L);  // [L, N]
        auto fwd_slice = st::select(fwd, 2, c);  // [L, N]
        auto diff = ft::max_abs_diff(fwd_slice, fwd_c);
        assert(diff < TOL);
    }

    // Roundtrip
    auto leaf = st::select(fwd, 0, L - 1);  // [N, C]
    auto rec = wavelet_packet_inverse_1d(leaf, make_wavelet("haar"), 0, L);
    assert(rec.sizes().equals(signal.sizes()));
    auto diff = ft::max_abs_diff(rec, signal);
    assert(diff < TOL);

    std::cout << "  test_dim_selection_2d passed." << std::endl;
}

static void test_dim_selection_3d() {
    // [B, N, C] with dim=1: transform along middle dim → [B, L, N, C]
    int64_t const B = 2, N = 16, C = 3, L = 2;

    auto signal = ft::make_signal({B, N, C}, 401);

    auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("db2"), 1, L);
    assert(fwd.dim() == 4);
    assert(fwd.size(0) == B);
    assert(fwd.size(1) == L);
    assert(fwd.size(2) == N);
    assert(fwd.size(3) == C);

    // Each (b, c) slice should match independent 1-D transform
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            auto signal_bc = st::select(st::select(signal, 0, b), 1, c);  // [N]
            auto fwd_bc = wavelet_packet_forward_1d(signal_bc, make_wavelet("db2"), -1, L);  // [L, N]
            auto fwd_slice = st::select(st::select(fwd, 0, b), 2, c);  // [L, N]
            auto diff = ft::max_abs_diff(fwd_slice, fwd_bc);
            assert(diff < TOL);
        }
    }

    // Roundtrip
    auto leaf = st::select(fwd, 1, L - 1);  // [B, N, C]
    auto rec = wavelet_packet_inverse_1d(leaf, make_wavelet("db2"), 1, L);
    assert(rec.sizes().equals(signal.sizes()));
    auto diff = ft::max_abs_diff(rec, signal);
    assert(diff < TOL);

    std::cout << "  test_dim_selection_3d passed." << std::endl;
}

static void test_dim_selection_negative() {
    // Verify negative dim works: dim=-2 on [B, N, C] should be equivalent to dim=1.
    int64_t const B = 2, N = 8, C = 4, L = 2;

    auto signal = ft::make_signal({B, N, C}, 501);

    auto fwd_pos = wavelet_packet_forward_1d(signal, make_wavelet("haar"), 1, L);
    auto fwd_neg = wavelet_packet_forward_1d(signal, make_wavelet("haar"), -2, L);
    assert(fwd_pos.sizes().equals(fwd_neg.sizes()));
    auto diff = ft::max_abs_diff(fwd_pos, fwd_neg);
    assert(diff < TOL);

    // Same for inverse
    auto leaf_pos = st::select(fwd_pos, 1, L - 1);
    auto leaf_neg = st::select(fwd_neg, 1, L - 1);
    auto rec_pos = wavelet_packet_inverse_1d(leaf_pos, make_wavelet("haar"), 1, L);
    auto rec_neg = wavelet_packet_inverse_1d(leaf_neg, make_wavelet("haar"), -2, L);
    auto diff_inv = ft::max_abs_diff(rec_pos, rec_neg);
    assert(diff_inv < TOL);

    std::cout << "  test_dim_selection_negative passed." << std::endl;
}

static void test_dim_default_is_last() {
    // dim=-1 (default) on [B, N] should match explicit dim=1.
    int64_t const B = 3, N = 16, L = 3;

    auto signal = ft::make_signal({B, N}, 601);

    auto fwd_default = wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, L);
    auto fwd_explicit = wavelet_packet_forward_1d(signal, make_wavelet("haar"), 1, L);
    assert(fwd_default.sizes().equals(fwd_explicit.sizes()));
    auto diff = ft::max_abs_diff(fwd_default, fwd_explicit);
    assert(diff < TOL);

    std::cout << "  test_dim_default_is_last passed." << std::endl;
}

// --- Perfect reconstruction tests ---

static void test_perfect_reconstruction(
    Wavelet const& wavelet,
    int64_t N,
    int64_t max_level,
    OrthMethod method,
    std::string const& label,
    uint64_t seed) {

    auto signal = ft::make_signal({N}, seed);

    auto fwd = wavelet_packet_forward_1d(signal, wavelet, -1, max_level, method);
    auto leaf = st::select(fwd, 0, max_level - 1);  // [N]
    auto reconstructed = wavelet_packet_inverse_1d(leaf, wavelet, -1, max_level, method);

    auto diff = ft::max_abs_diff(reconstructed, signal);
    if (diff > TOL) {
        std::cerr << "FAIL perfect reconstruction " << label
                  << " max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  perfect_reconstruction " << label
              << " OK (diff=" << diff << ")" << std::endl;
}

static void test_perfect_reconstruction_batch() {
    auto signal = ft::make_signal({5, 16}, 701);

    auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("db2"), -1, 2);
    auto leaf = st::select(fwd, 1, 1);  // [batch, N] — level index 1 is max_level-1 for L=2
    auto reconstructed = wavelet_packet_inverse_1d(leaf, make_wavelet("db2"), -1, 2);

    assert(reconstructed.sizes().equals(signal.sizes()));
    auto diff = ft::max_abs_diff(reconstructed, signal);
    if (diff > TOL) {
        std::cerr << "FAIL batch reconstruction max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_perfect_reconstruction_batch passed. (diff=" << diff << ")" << std::endl;
}

// --- Energy preservation test ---

static void test_energy_preservation() {
    auto signal = ft::make_signal({16}, 801);
    double const signal_energy = ft::norm_l2(signal);

    int64_t const L = 3;
    auto fwd = wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, L);
    // Each level's coefficients should preserve energy (Parseval's theorem)
    for (int64_t l = 0; l < L; ++l) {
        auto level_coeffs = st::select(fwd, 0, l);  // [N]
        double const coeff_energy = ft::norm_l2(level_coeffs);
        double const rel_diff = std::abs(coeff_energy - signal_energy) / signal_energy;
        if (rel_diff > TOL) {
            std::cerr << "FAIL energy preservation at level " << (l + 1)
                      << " rel_diff = " << rel_diff << std::endl;
            assert(false);
        }
    }
    std::cout << "  test_energy_preservation passed." << std::endl;
}

// --- Invalid input tests ---

static void test_invalid_max_level_zero() {
    auto signal = ft::make_signal({8}, 901);
    bool caught = false;
    try {
        wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, 0);
    } catch (std::invalid_argument const&) {
        caught = true;
    }
    assert(caught);
    std::cout << "  test_invalid_max_level_zero passed." << std::endl;
}

static void test_invalid_non_divisible() {
    auto signal = ft::make_signal({12}, 902);
    bool caught = false;
    try {
        wavelet_packet_forward_1d(signal, make_wavelet("haar"), -1, 4);  // 12 % 16 != 0
    } catch (std::invalid_argument const&) {
        caught = true;
    }
    assert(caught);
    std::cout << "  test_invalid_non_divisible passed." << std::endl;
}

static void test_invalid_signal_too_short() {
    auto signal = ft::make_signal({8}, 903);
    bool caught = false;
    try {
        wavelet_packet_forward_1d(signal, make_wavelet("db3"), -1, 2);  // dec_len=6, subband size = 8/2 = 4 < 6
    } catch (std::invalid_argument const&) {
        caught = true;
    }
    assert(caught);
    std::cout << "  test_invalid_signal_too_short passed." << std::endl;
}

// --- Natural to freq permutation tests ---

static void test_natural_to_freq_level1() {
    auto perm = st::to_int64_host(natural_to_freq_permutation(1));
    std::vector<int64_t> const expected = {0, 1};
    assert(perm == expected);
    std::cout << "  test_natural_to_freq_level1 passed." << std::endl;
}

static void test_natural_to_freq_level2() {
    // Gray code order for level 2: aa(0), ad(1), dd(3), da(2)
    auto perm = st::to_int64_host(natural_to_freq_permutation(2));
    std::vector<int64_t> const expected = {0, 1, 3, 2};
    assert(perm == expected);
    std::cout << "  test_natural_to_freq_level2 passed." << std::endl;
}

static void test_natural_to_freq_level3() {
    // Gray code order for level 3:
    // aaa(0), aad(1), add(3), ada(2), dda(6), ddd(7), dad(5), daa(4)
    auto perm = st::to_int64_host(natural_to_freq_permutation(3));
    std::vector<int64_t> const expected = {0, 1, 3, 2, 6, 7, 5, 4};
    assert(perm == expected);
    std::cout << "  test_natural_to_freq_level3 passed." << std::endl;
}

// ========================== 2-D tests ==========================

static void test_shapes_2d() {
    int64_t const H = 16, W = 16, L = 3;

    // Unbatched: [H, W] → [L, H, W]
    {
        auto signal = ft::make_signal({H, W}, 1001);
        auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"), {-2, -1}, L);
        assert(fwd.dim() == 3);
        assert(fwd.size(0) == L);
        assert(fwd.size(1) == H);
        assert(fwd.size(2) == W);

        auto leaf = st::select(fwd, 0, L - 1);
        auto rec = wavelet_packet_inverse_2d(leaf, make_wavelet("haar"), {-2, -1}, L);
        assert(rec.dim() == 2);
        assert(rec.size(0) == H);
        assert(rec.size(1) == W);
    }

    // Batched: [B, H, W] → [B, L, H, W]
    {
        int64_t const B = 3;
        auto signal = ft::make_signal({B, H, W}, 1002);
        auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"), {-2, -1}, L);
        assert(fwd.dim() == 4);
        assert(fwd.size(0) == B);
        assert(fwd.size(1) == L);
        assert(fwd.size(2) == H);
        assert(fwd.size(3) == W);

        auto leaf = st::select(fwd, 1, L - 1);
        auto rec = wavelet_packet_inverse_2d(leaf, make_wavelet("haar"), {-2, -1}, L);
        assert(rec.dim() == 3);
        assert(rec.size(0) == B);
        assert(rec.size(1) == H);
        assert(rec.size(2) == W);
    }

    // Multi-batch: [B1, B2, H, W] → [B1, B2, L, H, W]
    {
        int64_t const B1 = 2, B2 = 3;
        auto signal = ft::make_signal({B1, B2, H, W}, 1003);
        auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"), {-2, -1}, L);
        assert(fwd.dim() == 5);
        assert(fwd.size(0) == B1);
        assert(fwd.size(1) == B2);
        assert(fwd.size(2) == L);
        assert(fwd.size(3) == H);
        assert(fwd.size(4) == W);
    }

    std::cout << "  test_shapes_2d passed." << std::endl;
}

static void test_shapes_2d_rectangular() {
    int64_t const H = 16, W = 8, L = 2;

    auto signal = ft::make_signal({H, W}, 1101);
    auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"), {-2, -1}, L);
    assert(fwd.dim() == 3);
    assert(fwd.size(0) == L);
    assert(fwd.size(1) == H);
    assert(fwd.size(2) == W);

    std::cout << "  test_shapes_2d_rectangular passed." << std::endl;
}

static void test_perfect_reconstruction_2d(
    Wavelet const& wavelet,
    int64_t H, int64_t W,
    int64_t max_level,
    OrthMethod method,
    std::string const& label,
    uint64_t seed) {

    auto signal = ft::make_signal({H, W}, seed);

    auto fwd = wavelet_packet_forward_2d(signal, wavelet, {-2, -1}, max_level, method);
    auto leaf = st::select(fwd, 0, max_level - 1);
    auto reconstructed = wavelet_packet_inverse_2d(leaf, wavelet, {-2, -1}, max_level, method);

    auto diff = ft::max_abs_diff(reconstructed, signal);
    if (diff > TOL) {
        std::cerr << "FAIL 2D perfect reconstruction " << label
                  << " max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  2D perfect_reconstruction " << label
              << " OK (diff=" << diff << ")" << std::endl;
}

static void test_perfect_reconstruction_2d_batch() {
    auto signal = ft::make_signal({3, 16, 16}, 1201);

    auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("db2"), {-2, -1}, 2);
    auto leaf = st::select(fwd, 1, 1);
    auto reconstructed = wavelet_packet_inverse_2d(leaf, make_wavelet("db2"), {-2, -1}, 2);

    assert(reconstructed.sizes().equals(signal.sizes()));
    auto diff = ft::max_abs_diff(reconstructed, signal);
    if (diff > TOL) {
        std::cerr << "FAIL 2D batch reconstruction max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_perfect_reconstruction_2d_batch passed. (diff=" << diff << ")" << std::endl;
}

static void test_energy_preservation_2d() {
    auto signal = ft::make_signal({16, 16}, 1301);
    double const signal_energy = ft::norm_l2(signal);

    int64_t const L = 3;
    auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"), {-2, -1}, L);
    for (int64_t l = 0; l < L; ++l) {
        auto level_coeffs = st::select(fwd, 0, l);
        double const coeff_energy = ft::norm_l2(level_coeffs);
        double const rel_diff = std::abs(coeff_energy - signal_energy) / signal_energy;
        if (rel_diff > TOL) {
            std::cerr << "FAIL 2D energy preservation at level " << (l + 1)
                      << " rel_diff = " << rel_diff << std::endl;
            assert(false);
        }
    }
    std::cout << "  test_energy_preservation_2d passed." << std::endl;
}

static void test_auto_max_level_2d() {
    // haar, 16x16: max_level = min(4, 4) = 4
    {
        auto signal = ft::make_signal({16, 16}, 1401);
        auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"));
        assert(fwd.size(0) == 4);  // max_level
    }
    // haar, 16x8: max_level = min(4, 3) = 3
    {
        auto signal = ft::make_signal({16, 8}, 1402);
        auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"));
        assert(fwd.size(0) == 3);
    }
    // db2 (dec_len=4), 16x16: max_level = min(3, 3) = 3
    {
        auto signal = ft::make_signal({16, 16}, 1403);
        auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("db2"));
        assert(fwd.size(0) == 3);
    }
    std::cout << "  test_auto_max_level_2d passed." << std::endl;
}

static void test_dim_selection_2d_nondefault() {
    // [H, W, C] with dims=(0, 1): transform first two dims
    int64_t const H = 16, W = 16, C = 3, L = 2;

    auto signal = ft::make_signal({H, W, C}, 1501);
    auto fwd = wavelet_packet_forward_2d(signal, make_wavelet("haar"), {0, 1}, L);
    assert(fwd.dim() == 4);
    assert(fwd.size(0) == L);
    assert(fwd.size(1) == H);
    assert(fwd.size(2) == W);
    assert(fwd.size(3) == C);

    // Each channel should give same result as independent 2D transform
    for (int64_t c = 0; c < C; ++c) {
        auto signal_c = st::select(signal, 2, c);  // [H, W]
        auto fwd_c = wavelet_packet_forward_2d(signal_c, make_wavelet("haar"), {-2, -1}, L);
        auto fwd_slice = st::select(fwd, 3, c);  // [L, H, W]
        auto diff = ft::max_abs_diff(fwd_slice, fwd_c);
        assert(diff < TOL);
    }

    // Roundtrip
    auto leaf = st::select(fwd, 0, L - 1);  // [H, W, C]
    auto rec = wavelet_packet_inverse_2d(leaf, make_wavelet("haar"), {0, 1}, L);
    assert(rec.sizes().equals(signal.sizes()));
    auto diff = ft::max_abs_diff(rec, signal);
    assert(diff < TOL);

    std::cout << "  test_dim_selection_2d_nondefault passed." << std::endl;
}

int main() {
    std::cout << "block_diag_repeat tests:" << std::endl;
    test_block_diag_repeat_identity();
    test_block_diag_repeat_values();
    test_block_diag_repeat_single();

    std::cout << "compute_max_level tests:" << std::endl;
    test_compute_max_level();

    std::cout << "Output shape tests:" << std::endl;
    test_shapes_1d();

    std::cout << "Auto max_level tests:" << std::endl;
    test_auto_max_level();

    std::cout << "Dim selection tests:" << std::endl;
    test_dim_selection_2d();
    test_dim_selection_3d();
    test_dim_selection_negative();
    test_dim_default_is_last();

    std::cout << "Perfect reconstruction tests:" << std::endl;
    struct ReconCase {
        std::string wavelet_name;
        int64_t N;
        int64_t max_level;
    };
    std::vector<ReconCase> const recon_cases = {
        {"haar", 8, 3},
        {"haar", 16, 4},
        {"db2", 16, 2},
        {"db2", 16, 3},
        {"db3", 16, 2},
        {"db3", 32, 3},
    };
    uint64_t recon_seed = 2001;
    for (auto const& rc : recon_cases) {
        auto const w = make_wavelet(rc.wavelet_name);
        for (auto method : {OrthMethod::qr, OrthMethod::gramschmidt}) {
            std::string const method_tag = (method == OrthMethod::qr) ? "qr" : "gs";
            std::string const label = rc.wavelet_name + " N=" + std::to_string(rc.N) +
                " L=" + std::to_string(rc.max_level) + " " + method_tag;
            test_perfect_reconstruction(w, rc.N, rc.max_level, method, label, recon_seed++);
        }
    }

    test_perfect_reconstruction_batch();

    std::cout << "Energy preservation tests:" << std::endl;
    test_energy_preservation();

    std::cout << "Invalid input tests:" << std::endl;
    test_invalid_max_level_zero();
    test_invalid_non_divisible();
    test_invalid_signal_too_short();

    std::cout << "Natural to freq permutation tests:" << std::endl;
    test_natural_to_freq_level1();
    test_natural_to_freq_level2();
    test_natural_to_freq_level3();

    std::cout << "2D output shape tests:" << std::endl;
    test_shapes_2d();
    test_shapes_2d_rectangular();

    std::cout << "2D auto max_level tests:" << std::endl;
    test_auto_max_level_2d();

    std::cout << "2D dim selection tests:" << std::endl;
    test_dim_selection_2d_nondefault();

    std::cout << "2D perfect reconstruction tests:" << std::endl;
    struct ReconCase2D {
        std::string wavelet_name;
        int64_t H, W;
        int64_t max_level;
    };
    std::vector<ReconCase2D> const recon_cases_2d = {
        {"haar", 8, 8, 3},
        {"haar", 16, 16, 4},
        {"haar", 16, 8, 3},
        {"db2", 16, 16, 2},
        {"db2", 16, 16, 3},
        {"db3", 16, 16, 2},
        {"db3", 32, 32, 3},
    };
    uint64_t recon_seed_2d = 3001;
    for (auto const& rc : recon_cases_2d) {
        auto const w = make_wavelet(rc.wavelet_name);
        for (auto method : {OrthMethod::qr, OrthMethod::gramschmidt}) {
            std::string const method_tag = (method == OrthMethod::qr) ? "qr" : "gs";
            std::string const label = rc.wavelet_name + " " + std::to_string(rc.H) + "x" +
                std::to_string(rc.W) + " L=" + std::to_string(rc.max_level) + " " + method_tag;
            test_perfect_reconstruction_2d(w, rc.H, rc.W, rc.max_level, method, label, recon_seed_2d++);
        }
    }

    test_perfect_reconstruction_2d_batch();

    std::cout << "2D energy preservation tests:" << std::endl;
    test_energy_preservation_2d();

    std::cout << "All transform tests passed." << std::endl;
    return 0;
}
