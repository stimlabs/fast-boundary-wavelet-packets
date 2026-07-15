#pragma once

// Test-only convenience helpers for the stable-ABI unit tests.
//
// These build on the production stable helper layer in include/stable_ops.hpp
// but live with the tests: they are scaffolding (deterministic signal
// generation, identity construction, max-abs-diff comparison) that the shipped
// library does not need. Everything here uses only the stable ABI, so the unit
// tests compile under the same TORCH_TARGET_VERSION floor as fbwp.
//
// Reference tests (which must load .pt fixtures via the unstable torch::pickle
// loader) do NOT use this header; they use tests/stable_aten_bridge.hpp instead.

#include "stable_ops.hpp"

// aoti_torch_get_layout / aoti_torch_layout_sparse_coo — part of the same
// versioned C shim the stable Tensor already calls under the hood; used to
// answer is_sparse(), which stable::Tensor does not expose directly.
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

#include <cstdint>
#include <random>
#include <vector>

namespace fbwp::test {

namespace st = fbwp::stable;
using st::Tensor;
using st::Device;
using st::ScalarType;
using st::IntArrayRef;
namespace ho = torch::headeronly;

// A CPU device handle for the on-host tests.
inline Device cpu() { return Device(ho::DeviceType::CPU); }

// --- element-wise ops the comparisons need (all Scalar-free dispatch) ---

inline Tensor abs(Tensor const& t) { return st::call1("aten::abs", "", st::pack(t)); }
inline Tensor max_all(Tensor const& t) { return st::call1("aten::max", "", st::pack(t)); }
inline Tensor eq(Tensor const& a, Tensor const& b) {
    return st::call1("aten::eq", "Tensor", st::pack(a, b));
}

// max |a - b| as a host double. Both operands must be dense floating tensors.
inline double max_abs_diff(Tensor const& a, Tensor const& b) {
    return st::item_double(max_all(abs(st::sub(a, b))));
}

// L2 norm as a host double.
inline double norm_l2(Tensor const& t) { return st::item_double(st::native_norm(t)); }

// Is this a sparse-COO tensor? stable::Tensor has no is_sparse(), so read the
// layout enum from the C shim and compare to the sparse-COO value.
inline bool is_sparse(Tensor const& t) {
    int32_t layout = 0;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_layout(t.get(), &layout));
    return layout == aoti_torch_layout_sparse_coo();
}

// --- construction helpers ---

// n x n identity of the given dtype on CPU, built without eye (whose SymInt
// size arg is not stable-packable): broadcast-compare a column index vector
// against a row index vector, then cast the bool mask to the target dtype.
inline Tensor eye(int64_t n, ScalarType dtype) {
    Tensor idx = st::arange(0, n, 1, ScalarType::Long, cpu());   // [n]
    Tensor rows = st::reshape(idx, IntArrayRef{n, 1});
    Tensor cols = st::reshape(idx, IntArrayRef{1, n});
    return st::to_dtype(eq(rows, cols), dtype);                  // [n, n]
}

// 1-D tensor from host data.
inline Tensor tensor1d(std::vector<double> const& data, ScalarType dtype) {
    return st::tensor(data, dtype, cpu());
}

// rows x cols tensor from row-major host data.
inline Tensor tensor2d(int64_t rows, int64_t cols,
                       std::vector<double> const& data, ScalarType dtype) {
    return st::reshape(st::tensor(data, dtype, cpu()), IntArrayRef{rows, cols});
}

// Deterministic standard-normal signal of the given shape (replaces
// torch::randn in the tests — a fixed seed makes runs reproducible). Values are
// arbitrary but non-degenerate, which is all the reconstruction/energy tests
// need.
inline Tensor make_signal(std::vector<int64_t> const& shape, uint64_t seed,
                          ScalarType dtype = ScalarType::Double) {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> data(static_cast<size_t>(numel));
    for (auto& x : data) x = dist(gen);
    Tensor flat = st::tensor(data, dtype, cpu());
    return st::reshape(flat, IntArrayRef(shape.data(), static_cast<int64_t>(shape.size())));
}

}  // namespace fbwp::test
