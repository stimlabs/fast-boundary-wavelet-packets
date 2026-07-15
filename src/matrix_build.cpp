#include "matrix_build.hpp"

#include "orthogonalize.hpp"
#include "sparse_math.hpp"

namespace st = fbwp::stable;
using st::Tensor;
using st::ScalarType;
using st::Device;

Tensor construct_a(
    Wavelet const& wavelet,
    int64_t length,
    ScalarType dtype,
    Device device) {

    Tensor const dec_lo = st::tensor(wavelet.dec_lo, dtype, device);
    Tensor const dec_hi = st::tensor(wavelet.dec_hi, dtype, device);

    Tensor const analysis_lo = construct_strided_conv_matrix(dec_lo, length, 2);
    Tensor const analysis_hi = construct_strided_conv_matrix(dec_hi, length, 2);

    return st::cat({analysis_lo, analysis_hi});
}

Tensor construct_s(
    Wavelet const& wavelet,
    int64_t length,
    ScalarType dtype,
    Device device) {

    // Reconstruction filters are time-reversed (flipped) relative to their
    // stored form to produce the correct synthesis convolution matrix.
    Tensor const rec_lo = st::flip(st::tensor(wavelet.rec_lo, dtype, device), {0});
    Tensor const rec_hi = st::flip(st::tensor(wavelet.rec_hi, dtype, device), {0});

    Tensor const synthesis_lo = construct_strided_conv_matrix(rec_lo, length, 2);
    Tensor const synthesis_hi = construct_strided_conv_matrix(rec_hi, length, 2);

    return st::transpose(st::cat({synthesis_lo, synthesis_hi}), 0, 1);
}

Tensor construct_boundary_a(
    Wavelet const& wavelet,
    int64_t length,
    ScalarType dtype,
    Device device,
    OrthMethod method) {

    Tensor analysis = construct_a(wavelet, length, dtype, device);
    return orthogonalize(analysis, wavelet.dec_len(), method);
}

Tensor construct_boundary_s(
    Wavelet const& wavelet,
    int64_t length,
    ScalarType dtype,
    Device device,
    OrthMethod method) {

    Tensor synthesis = construct_s(wavelet, length, dtype, device);
    // S is orthogonalized in transposed form because orthogonalize() operates
    // on rows, and the boundary structure of S appears in its columns.
    synthesis = st::transpose(synthesis, 0, 1);
    synthesis = orthogonalize(synthesis, wavelet.rec_len(), method);
    return st::transpose(synthesis, 0, 1);
}
