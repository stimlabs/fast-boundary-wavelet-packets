"""fbwp - fast boundary wavelet packets.

Thin Python wrapper over the LibTorch stable-ABI operator library. The compiled
library (``libfbwp_ops``) registers its ops with the PyTorch dispatcher; this
module loads it and re-exports those ops under ``torch.ops.fbwp`` as plain
functions.

The compiled library links no libtorch variant: its stable-ABI symbols resolve
at load time against whatever torch the importing environment provides. That is
what lets the same wheel work against a CPU or CUDA torch build without a rebuild
and without a ``libtorch_cuda.so`` load failure.
"""

from __future__ import annotations

import ctypes
import glob
import os

import torch

__all__ = [
    "wavelet_packet_forward_1d",
    "wavelet_packet_inverse_1d",
    "wavelet_packet_forward_2d",
    "wavelet_packet_inverse_2d",
    "compute_max_level",
]


def _promote_stable_abi_symbols() -> None:
    """Make the stable-ABI C shim symbols globally resolvable.

    The operator library links no libtorch (so it carries no CPU/CUDA weld); its
    stable-ABI symbols (``aoti_torch_*``, ``torch_call_dispatcher``, ...) are
    resolved at load time. ``import torch`` loads ``libtorch_cpu.so`` with
    RTLD_LOCAL, so those symbols are not in the global scope our ``dlopen`` sees.
    Re-opening the same library (already mapped into the process) with
    RTLD_GLOBAL promotes its symbols to global without loading a second copy.
    ``libtorch_cpu.so`` ships in every torch wheel, CPU and CUDA alike, so this
    is variant-agnostic.
    """
    torch_lib = os.path.join(os.path.dirname(os.path.abspath(torch.__file__)), "lib")
    for name in ("libtorch_cpu.so", "libtorch_cpu.dylib"):
        path = os.path.join(torch_lib, name)
        if os.path.exists(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            return


def _load_ops() -> None:
    """Locate and load the compiled operator library sitting next to this file."""
    _promote_stable_abi_symbols()
    here = os.path.dirname(os.path.abspath(__file__))
    patterns = ("libfbwp_ops*.so", "libfbwp_ops*.dylib", "fbwp_ops*.pyd")
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(here, pattern)))
        if matches:
            torch.ops.load_library(matches[0])
            return
    raise ImportError(
        "fbwp: could not locate the compiled operator library (libfbwp_ops) "
        f"next to {__file__!r}. Was the package built with "
        "BUILD_PYTHON_BINDINGS=ON?"
    )


_load_ops()

_ops = torch.ops.fbwp


def wavelet_packet_forward_1d(
    input_signal: torch.Tensor,
    wavelet_name: str,
    dim: int = -1,
    max_level: int = -1,
    orth_method: str = "qr",
) -> torch.Tensor:
    """Forward 1-D wavelet packet transform."""
    return _ops.wavelet_packet_forward_1d(
        input_signal, wavelet_name, dim, max_level, orth_method)


def wavelet_packet_inverse_1d(
    leaf_coeffs: torch.Tensor,
    wavelet_name: str,
    dim: int = -1,
    max_level: int = -1,
    orth_method: str = "qr",
) -> torch.Tensor:
    """Inverse 1-D wavelet packet transform from leaf-level coefficients."""
    return _ops.wavelet_packet_inverse_1d(
        leaf_coeffs, wavelet_name, dim, max_level, orth_method)


def wavelet_packet_forward_2d(
    input_signal: torch.Tensor,
    wavelet_name: str,
    dims: tuple[int, int] = (-2, -1),
    max_level: int = -1,
    orth_method: str = "qr",
) -> torch.Tensor:
    """Forward 2-D wavelet packet transform (separable)."""
    return _ops.wavelet_packet_forward_2d(
        input_signal, wavelet_name, list(dims), max_level, orth_method)


def wavelet_packet_inverse_2d(
    leaf_coeffs: torch.Tensor,
    wavelet_name: str,
    dims: tuple[int, int] = (-2, -1),
    max_level: int = -1,
    orth_method: str = "qr",
) -> torch.Tensor:
    """Inverse 2-D wavelet packet transform from leaf-level coefficients (separable)."""
    return _ops.wavelet_packet_inverse_2d(
        leaf_coeffs, wavelet_name, list(dims), max_level, orth_method)


def compute_max_level(signal_length: int, dec_len: int) -> int:
    """Compute the maximum feasible wavelet packet decomposition level."""
    return _ops.compute_max_level(signal_length, dec_len)
