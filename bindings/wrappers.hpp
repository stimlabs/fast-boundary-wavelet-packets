#pragma once

#include "transform.hpp"
#include "wavelet.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace fbwp_bindings {

// Canonical stable-ABI wrappers. They take and return torch::stable::Tensor and
// translate the string/int arguments the Python entry points use into the
// library's Wavelet / OrthMethod types. The STABLE_TORCH_LIBRARY registration
// boxes these directly; the pybind path calls them through an aten<->stable
// bridge (bindings/aten_bridge.hpp).
//
// String args are std::string_view so TORCH_BOX can unbox the schema `str` type
// (it maps std::string_view -> std::string); `int[]` unboxes to std::vector.

inline torch::stable::Tensor forward_1d(
    torch::stable::Tensor const& input_signal,
    std::string_view wavelet_name,
    int64_t dim,
    int64_t max_level,
    std::string_view orth_method) {
    return wavelet_packet_forward_1d(
        input_signal, make_wavelet(std::string(wavelet_name)), dim, max_level,
        parse_orth_method(std::string(orth_method)));
}

inline torch::stable::Tensor inverse_1d(
    torch::stable::Tensor const& leaf_coeffs,
    std::string_view wavelet_name,
    int64_t dim,
    int64_t max_level,
    std::string_view orth_method) {
    return wavelet_packet_inverse_1d(
        leaf_coeffs, make_wavelet(std::string(wavelet_name)), dim, max_level,
        parse_orth_method(std::string(orth_method)));
}

inline torch::stable::Tensor forward_2d(
    torch::stable::Tensor const& input_signal,
    std::string_view wavelet_name,
    std::vector<int64_t> dims,
    int64_t max_level,
    std::string_view orth_method) {
    STD_TORCH_CHECK(dims.size() == 2, "dims must have exactly 2 elements");
    return wavelet_packet_forward_2d(
        input_signal, make_wavelet(std::string(wavelet_name)),
        std::array<int64_t, 2>{dims[0], dims[1]}, max_level,
        parse_orth_method(std::string(orth_method)));
}

inline torch::stable::Tensor inverse_2d(
    torch::stable::Tensor const& leaf_coeffs,
    std::string_view wavelet_name,
    std::vector<int64_t> dims,
    int64_t max_level,
    std::string_view orth_method) {
    STD_TORCH_CHECK(dims.size() == 2, "dims must have exactly 2 elements");
    return wavelet_packet_inverse_2d(
        leaf_coeffs, make_wavelet(std::string(wavelet_name)),
        std::array<int64_t, 2>{dims[0], dims[1]}, max_level,
        parse_orth_method(std::string(orth_method)));
}

}  // namespace fbwp_bindings
