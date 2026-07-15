#pragma once

// aten <-> stable bridge for the reference tests.
//
// The reference tests load .pt fixtures with torch::pickle_load, which has no
// stable-ABI equivalent, so they stay on the full (unstable) ATen API. fbwp's
// public functions, however, now take and return torch::stable::Tensor. This
// header converts across that boundary so the reference tests can keep doing
// their comparisons in ATen while calling the migrated library.
//
// Both directions go through AtenTensorHandle, the shared C-ABI representation:
// a stable::Tensor and an at::Tensor are two wrappers over the same underlying
// tensor object. These conversions live only in the tests; production code
// never mixes the two APIs.

#include <torch/torch.h>                              // full ATen (at::Tensor)
#include <torch/csrc/inductor/aoti_torch/utils.h>     // new_tensor_handle, ...
#include <torch/csrc/stable/tensor.h>                 // torch::stable::Tensor

#include <utility>

namespace fbwp::bridge {

// A CPU device handle, for calling the migrated fbwp entry points (which now
// take an explicit torch::stable::Device instead of TensorOptions).
inline torch::stable::Device cpu() {
    return torch::stable::Device(torch::headeronly::DeviceType::CPU);
}

// at::Tensor -> stable::Tensor. Hands a freshly heap-allocated at::Tensor to a
// new handle; the stable::Tensor takes ownership of it.
inline torch::stable::Tensor to_stable(at::Tensor tensor) {
    return torch::stable::Tensor(
        torch::aot_inductor::new_tensor_handle(std::move(tensor)));
}

// stable::Tensor -> at::Tensor. get() borrows the handle; reinterpreting it as
// an at::Tensor* and copying yields an at::Tensor that shares (refcounts) the
// same storage, so it stays valid after the stable::Tensor is gone.
inline at::Tensor to_aten(torch::stable::Tensor const& tensor) {
    return *torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor.get());
}

}  // namespace fbwp::bridge
