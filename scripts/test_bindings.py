"""Verify that both pybind11 (fbwp.*) and torch.ops (torch.ops.fbwp.*) bindings work."""

import torch
import fbwp

TOL = 1e-7
TEST_CASES_1D = [
    # (wavelet, signal_length, max_level, orth_method)
    ("haar", 16, 3, "qr"),
    ("haar", 32, 4, "gramschmidt"),
    ("db2", 16, 3, "qr"),
    ("db3", 32, 3, "gramschmidt"),
]
TEST_CASES_2D = [
    # (wavelet, size, max_level, orth_method)
    ("haar", 16, 3, "qr"),
    ("db2", 16, 2, "qr"),
    ("db3", 32, 2, "gramschmidt"),
]


def test_compute_max_level():
    cases = [(32, 4, 4), (16, 2, 4), (16, 4, 3), (8, 6, 1)]
    for signal_length, dec_len, expected in cases:
        pb = fbwp.compute_max_level(signal_length, dec_len)
        ops = torch.ops.fbwp.compute_max_level(signal_length, dec_len)
        assert pb == expected, f"pybind11: {pb} != {expected}"
        assert ops == expected, f"torch.ops: {ops} != {expected}"
    print("  compute_max_level: OK")


def test_forward_inverse_1d():
    for wavelet, length, max_level, orth in TEST_CASES_1D:
        x = torch.randn(2, length, dtype=torch.float64)

        # pybind11
        coeffs_pb = fbwp.wavelet_packet_forward_1d(x, wavelet, -1, max_level, orth)
        leaf_pb = coeffs_pb.select(1, max_level - 1)
        recon_pb = fbwp.wavelet_packet_inverse_1d(leaf_pb, wavelet, -1, max_level, orth)

        # torch.ops
        coeffs_ops = torch.ops.fbwp.wavelet_packet_forward_1d(x, wavelet, -1, max_level, orth)
        leaf_ops = coeffs_ops.select(1, max_level - 1)
        recon_ops = torch.ops.fbwp.wavelet_packet_inverse_1d(leaf_ops, wavelet, -1, max_level, orth)

        tag = f"{wavelet} L={length} lvl={max_level} {orth}"
        assert torch.allclose(coeffs_pb, coeffs_ops, atol=TOL), f"1D forward mismatch: {tag}"
        assert torch.allclose(recon_pb, recon_ops, atol=TOL), f"1D inverse mismatch: {tag}"
        assert torch.allclose(recon_pb, x, atol=TOL), f"1D round-trip failed: {tag}"

    print("  forward/inverse 1D: OK")


def test_forward_inverse_2d():
    for wavelet, size, max_level, orth in TEST_CASES_2D:
        x = torch.randn(1, size, size, dtype=torch.float64)
        dims = (-2, -1)

        # pybind11
        coeffs_pb = fbwp.wavelet_packet_forward_2d(x, wavelet, dims, max_level, orth)
        leaf_pb = coeffs_pb.select(1, max_level - 1)
        recon_pb = fbwp.wavelet_packet_inverse_2d(leaf_pb, wavelet, dims, max_level, orth)

        # torch.ops
        coeffs_ops = torch.ops.fbwp.wavelet_packet_forward_2d(x, wavelet, dims, max_level, orth)
        leaf_ops = coeffs_ops.select(1, max_level - 1)
        recon_ops = torch.ops.fbwp.wavelet_packet_inverse_2d(leaf_ops, wavelet, dims, max_level, orth)

        tag = f"{wavelet} {size}x{size} lvl={max_level} {orth}"
        assert torch.allclose(coeffs_pb, coeffs_ops, atol=TOL), f"2D forward mismatch: {tag}"
        assert torch.allclose(recon_pb, recon_ops, atol=TOL), f"2D inverse mismatch: {tag}"
        assert torch.allclose(recon_pb, x, atol=TOL), f"2D round-trip failed: {tag}"

    print("  forward/inverse 2D: OK")


def test_pybind11_defaults():
    """Verify pybind11 keyword defaults work."""
    x = torch.randn(1, 32, dtype=torch.float64)
    coeffs = fbwp.wavelet_packet_forward_1d(x, "db2")
    max_level = coeffs.size(1)
    leaf = coeffs.select(1, max_level - 1)
    recon = fbwp.wavelet_packet_inverse_1d(leaf, "db2")
    assert torch.allclose(recon, x, atol=TOL), "1D defaults round-trip failed"

    x2d = torch.randn(1, 16, 16, dtype=torch.float64)
    coeffs2d = fbwp.wavelet_packet_forward_2d(x2d, "db2")
    max_level_2d = coeffs2d.size(1)
    leaf2d = coeffs2d.select(1, max_level_2d - 1)
    recon2d = fbwp.wavelet_packet_inverse_2d(leaf2d, "db2")
    assert torch.allclose(recon2d, x2d, atol=TOL), "2D defaults round-trip failed"

    print("  pybind11 defaults: OK")


if __name__ == "__main__":
    print("Testing bindings...")
    test_compute_max_level()
    test_forward_inverse_1d()
    test_forward_inverse_2d()
    test_pybind11_defaults()
    print("All binding tests passed.")
