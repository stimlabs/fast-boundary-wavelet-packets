#include "wrappers.hpp"

#include <torch/library.h>

using namespace fbwp_bindings;

TORCH_LIBRARY(fbwp, m) {
    m.def(
        "wavelet_packet_forward_1d("
        "Tensor input_signal, "
        "str wavelet_name, "
        "int dim=-1, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor",
        &forward_wrapper);

    m.def(
        "wavelet_packet_inverse_1d("
        "Tensor leaf_coeffs, "
        "str wavelet_name, "
        "int dim=-1, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor",
        &inverse_wrapper);

    m.def(
        "wavelet_packet_forward_2d("
        "Tensor input_signal, "
        "str wavelet_name, "
        "int[] dims, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor",
        &forward_2d_wrapper);

    m.def(
        "wavelet_packet_inverse_2d("
        "Tensor leaf_coeffs, "
        "str wavelet_name, "
        "int[] dims, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor",
        &inverse_2d_wrapper);

    m.def(
        "compute_max_level("
        "int signal_length, "
        "int dec_len"
        ") -> int",
        &compute_max_level);
}
