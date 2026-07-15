#pragma once

// aten <-> stable bridge for the pybind path.
//
// The pybind module is inherently version-locked (pybind11 + torch_python), so
// it stays on the full ATen API and exposes at::Tensor to Python. fbwp's core,
// however, speaks torch::stable::Tensor. This header converts across that
// boundary so the pybind wrappers can call the migrated (stable) library. A
// stable::Tensor and an at::Tensor are two wrappers over the same underlying
// tensor object (an AtenTensorHandle).

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/stable/tensor.h>

#include <utility>

namespace fbwp_bindings {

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

}  // namespace fbwp_bindings
