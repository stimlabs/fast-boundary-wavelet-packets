#include "wrappers.hpp"

#include <torch/extension.h>

using namespace fbwp_bindings;

PYBIND11_MODULE(fbwp, m) {
    m.doc() = "Fast boundary wavelet packets — C++ / LibTorch implementation";

    m.def("wavelet_packet_forward_1d", &forward_wrapper,
          "Forward 1-D wavelet packet transform",
          py::arg("input_signal"),
          py::arg("wavelet_name"),
          py::arg("dim") = -1,
          py::arg("max_level") = -1,
          py::arg("orth_method") = "qr");

    m.def("wavelet_packet_inverse_1d", &inverse_wrapper,
          "Inverse 1-D wavelet packet transform from leaf-level coefficients",
          py::arg("leaf_coeffs"),
          py::arg("wavelet_name"),
          py::arg("dim") = -1,
          py::arg("max_level") = -1,
          py::arg("orth_method") = "qr");

    m.def("wavelet_packet_forward_2d", &forward_2d_wrapper,
          "Forward 2-D wavelet packet transform (separable)",
          py::arg("input_signal"),
          py::arg("wavelet_name"),
          py::arg("dims") = std::vector<int64_t>{-2, -1},
          py::arg("max_level") = -1,
          py::arg("orth_method") = "qr");

    m.def("wavelet_packet_inverse_2d", &inverse_2d_wrapper,
          "Inverse 2-D wavelet packet transform from leaf-level coefficients (separable)",
          py::arg("leaf_coeffs"),
          py::arg("wavelet_name"),
          py::arg("dims") = std::vector<int64_t>{-2, -1},
          py::arg("max_level") = -1,
          py::arg("orth_method") = "qr");

    m.def("compute_max_level", &compute_max_level,
          "Compute the maximum feasible wavelet packet decomposition level",
          py::arg("signal_length"),
          py::arg("dec_len"));
}
