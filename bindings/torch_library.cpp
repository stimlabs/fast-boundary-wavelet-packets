#include "wrappers.hpp"

#include <torch/csrc/stable/library.h>

using namespace fbwp_bindings;

// Ops are registered under CompositeImplicitAutograd: each is composed entirely
// of other aten ops (no kernel of its own), so it is backend-agnostic and
// autograd flows through its constituents.
STABLE_TORCH_LIBRARY(fbwp, m) {
    m.def(
        "wavelet_packet_forward_1d("
        "Tensor input_signal, "
        "str wavelet_name, "
        "int dim=-1, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor");

    m.def(
        "wavelet_packet_inverse_1d("
        "Tensor leaf_coeffs, "
        "str wavelet_name, "
        "int dim=-1, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor");

    m.def(
        "wavelet_packet_forward_2d("
        "Tensor input_signal, "
        "str wavelet_name, "
        "int[] dims, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor");

    m.def(
        "wavelet_packet_inverse_2d("
        "Tensor leaf_coeffs, "
        "str wavelet_name, "
        "int[] dims, "
        "int max_level=-1, "
        "str orth_method=\"qr\""
        ") -> Tensor");

    m.def(
        "compute_max_level("
        "int signal_length, "
        "int dec_len"
        ") -> int");
}

STABLE_TORCH_LIBRARY_IMPL(fbwp, CompositeImplicitAutograd, m) {
    m.impl("wavelet_packet_forward_1d", TORCH_BOX(&forward_1d));
    m.impl("wavelet_packet_inverse_1d", TORCH_BOX(&inverse_1d));
    m.impl("wavelet_packet_forward_2d", TORCH_BOX(&forward_2d));
    m.impl("wavelet_packet_inverse_2d", TORCH_BOX(&inverse_2d));
    m.impl("compute_max_level", TORCH_BOX(&compute_max_level));
}
