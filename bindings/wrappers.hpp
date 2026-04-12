#pragma once

#include "transform.hpp"
#include "wavelet.hpp"

namespace fbwp_bindings {

    inline torch::Tensor forward_wrapper(
        torch::Tensor const& input_signal,
        std::string const& wavelet_name,
        int64_t dim,
        int64_t max_level,
        std::string const& orth_method) {
        return wavelet_packet_forward_1d(
            input_signal, make_wavelet(wavelet_name), dim, max_level,
            parse_orth_method(orth_method));
    }

    inline torch::Tensor inverse_wrapper(
        torch::Tensor const& leaf_coeffs,
        std::string const& wavelet_name,
        int64_t dim,
        int64_t max_level,
        std::string const& orth_method) {
        return wavelet_packet_inverse_1d(
            leaf_coeffs, make_wavelet(wavelet_name), dim, max_level,
            parse_orth_method(orth_method));
    }

    inline torch::Tensor forward_2d_wrapper(
        torch::Tensor const& input_signal,
        std::string const& wavelet_name,
        std::vector<int64_t> dims,
        int64_t max_level,
        std::string const& orth_method) {
        if (dims.size() != 2) {
            throw std::invalid_argument("dims must have exactly 2 elements");
        }
        return wavelet_packet_forward_2d(
            input_signal, make_wavelet(wavelet_name),
            {dims[0], dims[1]}, max_level,
            parse_orth_method(orth_method));
    }

    inline torch::Tensor inverse_2d_wrapper(
        torch::Tensor const& leaf_coeffs,
        std::string const& wavelet_name,
        std::vector<int64_t> dims,
        int64_t max_level,
        std::string const& orth_method) {
        if (dims.size() != 2) {
            throw std::invalid_argument("dims must have exactly 2 elements");
        }
        return wavelet_packet_inverse_2d(
            leaf_coeffs, make_wavelet(wavelet_name),
            {dims[0], dims[1]}, max_level,
            parse_orth_method(orth_method));
    }

}  // namespace fbwp_bindings
