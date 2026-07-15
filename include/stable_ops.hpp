#pragma once

// Stable-ABI helper layer for the fbwp migration.
//
// fbwp is migrating off the unstable LibTorch C++ API onto the stable ABI so
// the compiled module is not welded to one torch version. This header provides
// the reusable primitives and thin op wrappers the migration needs, using ONLY
// the stable/headeronly headers (no <torch/torch.h>, no ATen, no c10).
//
// Three layers, mirroring docs/stable-abi-op-migration.md:
//   1. core dispatch primitives (pack / call / call1) over torch_call_dispatcher
//   2. thin wrappers around torch::stable::ops.h convenience functions
//   3. boxed-dispatch wrappers for ops that have no stable convenience wrapper
//
// Every op here was chosen from the migration map; see that doc for the source
// call sites each one replaces. Ops proven end-to-end by tests/test_stable_ops.

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/macros/Macros.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace fbwp::stable {

namespace sd = torch::stable::detail;
namespace ho = torch::headeronly;

using torch::stable::Device;
using torch::stable::Tensor;
using ScalarType = ho::ScalarType;
using Layout = ho::Layout;
using IntArrayRef = ho::IntHeaderOnlyArrayRef;

// ---------------------------------------------------------------------------
// 1. Core dispatch primitives
// ---------------------------------------------------------------------------

// Pack arguments into a StableIValue stack, left to right. Each argument is
// converted with torch::stable::detail::from, so anything `from` supports works
// here: Tensor, ScalarType, Layout, Device, bool, int64_t, double, std::string,
// std::optional<T> (nullopt -> None), and std::vector<T> / ArrayRef (-> list).
template <class... Args>
inline std::vector<StableIValue> pack(Args&&... args) {
    return {sd::from(std::forward<Args>(args))...};
}

// Call an ATen op through the boxed dispatcher. On return, stack[0..nreturns)
// hold the results (populated left to right). The base (unnamed) overload is
// "", NOT "default". `extension_build_version` is the current TORCH_ABI_VERSION.
//
// The stack must be at least max(nargs, nreturns) wide; for every op used here
// nargs >= nreturns, so a stack built from the op's arguments always suffices.
inline void call(char const* op, char const* overload,
                 std::vector<StableIValue>& stack) {
    TORCH_ERROR_CODE_CHECK(
        torch_call_dispatcher(op, overload, stack.data(), TORCH_ABI_VERSION));
}

// Convenience for the common single-tensor-return case.
inline Tensor call1(char const* op, char const* overload,
                    std::vector<StableIValue> stack) {
    call(op, overload, stack);
    return sd::to<Tensor>(stack[0]);
}

// ---------------------------------------------------------------------------
// 3a. dtype cast (used by the tensor() factories below)
// ---------------------------------------------------------------------------

// aten::to.dtype(Tensor self, ScalarType dtype, bool non_blocking, bool copy,
//                MemoryFormat? memory_format) -> Tensor
inline Tensor to_dtype(Tensor const& self, ScalarType dtype) {
    return call1("aten::to", "dtype",
                 pack(self, dtype, /*non_blocking=*/false, /*copy=*/false, std::nullopt));
}

// Dtype classification for the Scalar workarounds below. Complex and bool are
// deliberately unsupported: routing them through double would silently mangle
// them, so the scalar ops reject anything outside these two sets.
constexpr bool is_floating(ScalarType t) {
    return t == ScalarType::Float || t == ScalarType::Double ||
           t == ScalarType::Half || t == ScalarType::BFloat16;
}
constexpr bool is_integral(ScalarType t) {
    return t == ScalarType::Long || t == ScalarType::Int ||
           t == ScalarType::Short || t == ScalarType::Char ||
           t == ScalarType::Byte;
}

// Build a 0-dim tensor holding `value` in self's dtype/device (the stand-in
// for unpackable Scalar args). For an integral self a fractional value is
// rejected rather than truncated: the aten Scalar ops these replace promote
// (long != 0.5 is elementwise true, long * 2.5 yields float), so truncating
// would silently compute something different from the op being emulated.
// Magnitudes beyond 2^53 also lose precision through full's double fill, but
// index-sized values are exact.
inline Tensor scalar_like(Tensor const& self, double value) {
    ScalarType const dtype = self.scalar_type();
    STD_TORCH_CHECK(is_floating(dtype) || is_integral(dtype),
                    "fbwp::stable: scalar ops support floating and integral dtypes only");
    STD_TORCH_CHECK(!is_integral(dtype) || std::trunc(value) == value,
                    "fbwp::stable: fractional scalar with integral tensor would be truncated");
    return torch::stable::full(IntArrayRef{}, value, dtype, std::nullopt,
                               self.device());
}

// ---------------------------------------------------------------------------
// 2. Factory / creation ops (thin wrappers over ops.h where available)
// ---------------------------------------------------------------------------

// torch::ones / torch::zeros have no stable wrapper; both are `full`.
inline Tensor full(IntArrayRef size, double fill_value, ScalarType dtype, Device device) {
    return torch::stable::full(size, fill_value, dtype, std::nullopt, device);
}
inline Tensor ones(IntArrayRef size, ScalarType dtype, Device device) {
    return torch::stable::full(size, 1.0, dtype, std::nullopt, device);
}
inline Tensor zeros(IntArrayRef size, ScalarType dtype, Device device) {
    return torch::stable::full(size, 0.0, dtype, std::nullopt, device);
}
inline Tensor empty(IntArrayRef size, ScalarType dtype, Device device) {
    return torch::stable::empty(size, dtype, std::nullopt, device);
}
inline Tensor empty_like(Tensor const& self) {
    return torch::stable::empty_like(self);
}

// torch::tensor has no factory op: build a non-owning CPU view over the host
// data with from_blob, then `to(copy=true)` to cast/move in one copy so the
// result owns its storage and the caller's buffer may expire. from_blob must
// be given CPU: it wraps the pointer without copying, so the device argument
// must describe where the memory actually lives. 1-D result; reshape at the
// call site if needed.
inline Tensor tensor(std::vector<int64_t> const& data, Device device) {
    int64_t const n = static_cast<int64_t>(data.size());
    Tensor view = torch::stable::from_blob(
        const_cast<int64_t*>(data.data()), IntArrayRef{n}, IntArrayRef{1},
        Device(ho::DeviceType::CPU), ScalarType::Long);
    return torch::stable::to(view, ScalarType::Long, std::nullopt, device,
                             std::nullopt, /*non_blocking=*/false, /*copy=*/true);
}
inline Tensor tensor(std::vector<double> const& data, ScalarType dtype, Device device) {
    int64_t const n = static_cast<int64_t>(data.size());
    Tensor view = torch::stable::from_blob(
        const_cast<double*>(data.data()), IntArrayRef{n}, IntArrayRef{1},
        Device(ho::DeviceType::CPU), ScalarType::Double);
    return torch::stable::to(view, dtype, std::nullopt, device,
                             std::nullopt, /*non_blocking=*/false, /*copy=*/true);
}

// torch::arange: aten::arange takes Scalar args, which are NOT a stable
// packable type. Build it on-device with no host->device copy of the range:
// seed a length-n tensor with [start, step, step, ...] (element 0 = start, rest
// = step) and prefix-sum it, giving [start, start+step, ...]. `full` routes
// through a C-shim that accepts the fill as a plain double, and cumsum's args
// are all Scalar-free.
inline Tensor arange(int64_t start, int64_t end, int64_t step,
                     ScalarType dtype, Device device) {
    STD_TORCH_CHECK(step != 0, "fbwp::stable::arange: step must be nonzero");
    int64_t n = 0;
    if (step > 0 && end > start) n = (end - start + step - 1) / step;
    else if (step < 0 && end < start) n = (start - end + (-step) - 1) / (-step);

    Tensor seed = torch::stable::full(IntArrayRef{n}, static_cast<double>(step),
                                      ScalarType::Long, std::nullopt, device);
    if (n > 0) {
        Tensor first = torch::stable::narrow(seed, 0, 0, 1);  // view of element 0
        Tensor start0d = torch::stable::full(IntArrayRef{1}, static_cast<double>(start),
                                             ScalarType::Long, std::nullopt, device);
        torch::stable::copy_(first, start0d);                 // seed[0] = start
    }
    // aten::cumsum(Tensor self, int dim, *, ScalarType? dtype=None)
    Tensor range = call1("aten::cumsum", "", pack(seed, static_cast<int64_t>(0), std::nullopt));
    return dtype == ScalarType::Long ? range : to_dtype(range, dtype);
}

// ---------------------------------------------------------------------------
// 2/3. Linear algebra and matmul
// ---------------------------------------------------------------------------

// torch::mm on the sparse path: use aten::mm directly (do NOT substitute the
// matmul wrapper). Proven for sparse@dense in tests/test_stable_ops.
inline Tensor mm(Tensor const& self, Tensor const& mat2) {
    return call1("aten::mm", "", pack(self, mat2));
}

// torch::linalg_qr -> two returns (Q, R).
inline std::pair<Tensor, Tensor> linalg_qr(Tensor const& a,
                                           std::string mode = "reduced") {
    auto stack = pack(a, mode);
    call("aten::linalg_qr", "", stack);
    return {sd::to<Tensor>(stack[0]), sd::to<Tensor>(stack[1])};
}

// torch::native_norm(self, p=2): aten::native_norm takes a Scalar p, which has
// no StableIValue representation, so compute the L2 norm from Scalar-free ops:
// sqrt(sum(self*self)). mul.Tensor / sqrt / sum all avoid Scalar args.
inline Tensor mul(Tensor const& a, Tensor const& b) {
    return call1("aten::mul", "Tensor", pack(a, b));
}
inline Tensor sqrt(Tensor const& self) {
    return call1("aten::sqrt", "", pack(self));
}
inline Tensor native_norm(Tensor const& self, double p = 2.0) {
    STD_TORCH_CHECK(p == 2.0, "fbwp::stable::native_norm supports p==2 only");
    return sqrt(torch::stable::sum(mul(self, self)));
}

// ---------------------------------------------------------------------------
// 3. Sparse construction and accessors
// ---------------------------------------------------------------------------

// torch::sparse_coo_tensor(indices, values, size).
inline Tensor sparse_coo_tensor(Tensor const& indices, Tensor const& values,
                                IntArrayRef size) {
    return call1("aten::sparse_coo_tensor", "indices_size",
                 pack(indices, values, size, std::nullopt, std::nullopt,
                      std::nullopt, std::nullopt, std::nullopt));
}
inline Tensor coalesce(Tensor const& t) { return call1("aten::coalesce", "", pack(t)); }
inline Tensor sparse_indices(Tensor const& t) { return call1("aten::indices", "", pack(t)); }
inline Tensor sparse_values(Tensor const& t) { return call1("aten::values", "", pack(t)); }
inline Tensor to_dense(Tensor const& t) {
    return call1("aten::to_dense", "", pack(t, std::nullopt, std::nullopt));
}
inline Tensor to_sparse(Tensor const& t) {
    return call1("aten::to_sparse", "", pack(t, std::nullopt, std::nullopt, std::nullopt));
}

// ---------------------------------------------------------------------------
// 3. Shape / view / reordering
// ---------------------------------------------------------------------------

inline Tensor reshape(Tensor const& self, IntArrayRef shape) {
    return torch::stable::reshape(self, shape);
}
inline Tensor contiguous(Tensor const& self) {
    return torch::stable::contiguous(self);
}
inline Tensor unsqueeze(Tensor const& self, int64_t dim) {
    return torch::stable::unsqueeze(self, dim);
}
inline Tensor clone(Tensor const& self) { return torch::stable::clone(self); }

inline Tensor transpose(Tensor const& x, int64_t dim0, int64_t dim1) {
    return torch::stable::transpose(x, dim0, dim1);
}

// tensor[i] along dim -> select; narrow/zero_ pass through to ops.h wrappers.
// narrow returns a view that aliases self's storage (writes through it).
inline Tensor select(Tensor const& self, int64_t dim, int64_t index) {
    return torch::stable::select(self, dim, index);
}
inline Tensor narrow(Tensor& self, int64_t dim, int64_t start, int64_t length) {
    return torch::stable::narrow(self, dim, start, length);
}
inline Tensor zero_(Tensor& self) { return torch::stable::zero_(self); }

inline Tensor permute(Tensor const& self, IntArrayRef dims) {
    return call1("aten::permute", "", pack(self, dims));
}
inline Tensor flip(Tensor const& self, IntArrayRef dims) {
    return call1("aten::flip", "", pack(self, dims));
}

// torch::movedim, int and int-list forms.
inline Tensor movedim(Tensor const& self, int64_t source, int64_t destination) {
    return call1("aten::movedim", "int", pack(self, source, destination));
}
inline Tensor movedim(Tensor const& self, IntArrayRef source, IntArrayRef destination) {
    return call1("aten::movedim", "intlist", pack(self, source, destination));
}

// torch::Tensor::slice(): the step==1 case maps to the narrow wrapper (note
// narrow takes length = end - start, not end). Like narrow, the result is a
// view aliasing self's storage -- writes through the returned tensor land in
// self, even though self is taken by const& (view creation itself does not
// mutate). step!=1 is not supported because aten::slice.Tensor takes SymInt
// args, which are not a stable packable type.
inline Tensor slice(Tensor const& self, int64_t dim, int64_t start, int64_t end) {
    Tensor s = self;  // stable narrow wants a non-const reference
    return torch::stable::narrow(s, dim, start, end - start);
}

// torch::stack / torch::cat: the tensor list packs directly via from(vector).
inline Tensor stack(std::vector<Tensor> const& tensors, int64_t dim = 0) {
    return call1("aten::stack", "", pack(tensors, dim));
}
inline Tensor cat(std::vector<Tensor> const& tensors, int64_t dim = 0) {
    return call1("aten::cat", "", pack(tensors, dim));
}

// ---------------------------------------------------------------------------
// 3. Data movement / in-place / indexing
// ---------------------------------------------------------------------------

inline Tensor copy_(Tensor& self, Tensor const& src) {
    return torch::stable::copy_(self, src);
}

// inv.scatter_(dim, index, src) -> aten::scatter_.src (in place; returns self).
inline Tensor scatter_(Tensor& self, int64_t dim, Tensor const& index,
                       Tensor const& src) {
    auto stack = pack(self, dim, index, src);
    call("aten::scatter_", "src", stack);
    return sd::to<Tensor>(stack[0]);
}

// self.index_fill_(dim, index, value): the int_Scalar overload's Scalar has no
// StableIValue representation, so fill via int_Tensor with a 0-dim value tensor.
inline Tensor index_fill_(Tensor& self, int64_t dim, Tensor const& index,
                          double value) {
    auto stack = pack(self, dim, index, scalar_like(self, value));
    call("aten::index_fill_", "int_Tensor", stack);
    return sd::to<Tensor>(stack[0]);
}

// The two Tensor::index({...}) call sites split by index kind:
//   long-index row selection -> index_select
//   boolean-mask selection    -> masked_select
inline Tensor index_select(Tensor const& self, int64_t dim, Tensor const& index) {
    return call1("aten::index_select", "", pack(self, dim, index));
}
inline Tensor masked_select(Tensor const& self, Tensor const& mask) {
    return call1("aten::masked_select", "", pack(self, mask));
}

// torch::unique_consecutive -> three returns (output, inverse, counts).
inline std::tuple<Tensor, Tensor, Tensor> unique_consecutive(
    Tensor const& self, bool return_inverse = false, bool return_counts = false,
    std::optional<int64_t> dim = std::nullopt) {
    auto stack = pack(self, return_inverse, return_counts, dim);
    call("aten::unique_consecutive", "", stack);
    return {sd::to<Tensor>(stack[0]), sd::to<Tensor>(stack[1]),
            sd::to<Tensor>(stack[2])};
}

// ---------------------------------------------------------------------------
// Scalar-alpha workarounds (aten::add / aten::sub carry a Scalar alpha that is
// unpackable via the boxed dispatcher; aten::subtract has a C-shim taking alpha
// as a native double, so route additions through it).
// ---------------------------------------------------------------------------

// self + value, computed as subtract(self, full(-value)) with the default
// alpha=1.0 (self - (-value)). aten::subtract's alpha is a float, and on integer
// tensors a floating alpha is rejected, so integral inputs are lifted to double
// for the op and cast back (exact for index-sized magnitudes). `value`
// broadcasts from a 0-dim tensor.
inline Tensor add_scalar(Tensor const& self, double value) {
    ScalarType const dtype = self.scalar_type();
    STD_TORCH_CHECK(is_floating(dtype) || is_integral(dtype),
                    "fbwp::stable::add_scalar supports floating and integral dtypes only");
    bool const integral = is_integral(dtype);
    Tensor work = integral ? to_dtype(self, ScalarType::Double) : self;
    Tensor neg = torch::stable::full(IntArrayRef{}, -value, work.scalar_type(),
                                     std::nullopt, self.device());
    Tensor sum = torch::stable::subtract(work, neg);  // work - (-value) = work + value
    return integral ? to_dtype(sum, dtype) : sum;
}

// Sparse a + b: sum by concatenating COO entries and coalescing (coalesce merges
// duplicate coordinates by adding their values).
inline Tensor sparse_add(Tensor const& a, Tensor const& b) {
    STD_TORCH_CHECK(a.dim() == b.dim(),
                    "fbwp::stable::sparse_add: rank mismatch");
    for (int64_t d = 0; d < a.dim(); ++d) {
        STD_TORCH_CHECK(a.size(d) == b.size(d),
                        "fbwp::stable::sparse_add: size mismatch");
    }
    Tensor ac = coalesce(a);
    Tensor bc = coalesce(b);
    Tensor idx = cat({sparse_indices(ac), sparse_indices(bc)}, /*dim=*/1);
    Tensor val = cat({sparse_values(ac), sparse_values(bc)}, /*dim=*/0);
    return coalesce(sparse_coo_tensor(idx, val, a.sizes()));
}

// Dense a - b (floating tensors): subtract with the default alpha=1.0.
inline Tensor sub(Tensor const& a, Tensor const& b) {
    return torch::stable::subtract(a, b);
}

// self != value: aten::ne.Scalar's Scalar is unpackable, so compare against a
// 0-dim tensor via ne.Tensor. Returns a bool mask.
inline Tensor ne_scalar(Tensor const& self, double value) {
    return call1("aten::ne", "Tensor", pack(self, scalar_like(self, value)));
}

// self * value (dense): aten::mul.Scalar's Scalar is unpackable, so multiply by
// a 0-dim tensor via mul.Tensor.
inline Tensor mul_scalar(Tensor const& self, double value) {
    return mul(self, scalar_like(self, value));
}

// scalar * sparse: scale a sparse tensor by scaling its (dense) values vector.
inline Tensor sparse_scale(Tensor const& sparse, double value) {
    Tensor c = coalesce(sparse);
    return sparse_coo_tensor(sparse_indices(c), mul_scalar(sparse_values(c), value),
                             c.sizes());
}

// Host readback helpers (replace Tensor::item<...>()). Copy to a CPU tensor
// first so device tensors are handled; small tensors only (indices, scalars).
inline double item_double(Tensor const& t) {
    STD_TORCH_CHECK(t.numel() == 1,
                    "fbwp::stable::item_double: tensor must have exactly one element");
    Device cpu(ho::DeviceType::CPU);
    Tensor src = t.scalar_type() == ScalarType::Double ? t : to_dtype(t, ScalarType::Double);
    Tensor host = torch::stable::empty(IntArrayRef{1}, ScalarType::Double,
                                       std::nullopt, cpu);
    torch::stable::copy_(host, src);
    return static_cast<double const*>(host.data_ptr())[0];
}
inline std::vector<int64_t> to_int64_host(Tensor const& t) {
    int64_t const n = t.numel();
    Device cpu(ho::DeviceType::CPU);
    Tensor host = torch::stable::empty(IntArrayRef{n}, ScalarType::Long, std::nullopt, cpu);
    torch::stable::copy_(host, t);
    int64_t const* p = static_cast<int64_t const*>(host.data_ptr());
    return std::vector<int64_t>(p, p + n);
}

}  // namespace fbwp::stable
