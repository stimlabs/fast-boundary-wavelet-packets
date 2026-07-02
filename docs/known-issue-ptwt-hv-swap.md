# Known issue: `ptwt` swaps H/V subbands when `separable=True`

Filed upstream: https://github.com/v0lta/PyTorch-Wavelet-Toolbox/issues/137

## Summary

`ptwt.WaveletPacket2D`'s separable code path (`separable=True`, the only mode
this project implements — see `CLAUDE.md`) assigns the horizontal-detail and
vertical-detail subbands to the wrong node letters. For an identical input
image, `pywt.WaveletPacket2D` (the official reference) and `ptwt.WaveletPacket2D`
with `separable=True` disagree on which physical axis of variation lands in
node `'h'` vs node `'v'` — the non-separable path (`separable=False`, the
default) is correct in both libraries.

Reproduced in `scripts/reproduce_ptwt_separable_hv_swap.py`, which loops over
`mode in ["reflect", "boundary"]` x `separable in [False, True]` for `ptwt`
against a constant `pywt` reference and prints natural- and freq-order node
labels side by side. Result: the swap occurs in **all** `separable=True`
configurations regardless of `mode`, and in **none** of the `separable=False`
configurations.

## Root cause: two instances of the same swap in `reference/`

Both live in tuple construction for the `(horizontal, vertical, diagonal)`
detail triple, and both violate `WaveletDetailTuple2d`'s own documented axis
convention.

**`reference/src/ptwt/constants.py:166-180`** — `WaveletDetailTuple2d`
declares the convention that the rest of the bug report is checked against:

> "We follow the pywt convention for the orientation of axes, i.e. axis 0 is
> horizontal and axis 1 vertical."

i.e. `horizontal` should carry axis-0 (rows/H) variation, `vertical` should
carry axis-1 (cols/W) variation.

**`reference/src/ptwt/matmul_transform_2.py:514-529`** —
`MatrixWavedec2.__call__`, separable branch (hit when `mode="boundary"`):

```python
a_coeffs, d_coeffs = torch.split(ll, current_height // 2, dim=-2)  # split on H
ll, lh = torch.split(a_coeffs, current_width // 2, dim=-1)         # lh varies along W only
hl, hh = torch.split(d_coeffs, current_width // 2, dim=-1)         # hl varies along H only

split_list.append(WaveletDetailTuple2d(lh, hl, hh))
```
`lh` (W-varying) is placed in the `horizontal` slot; `hl` (H-varying) is
placed in the `vertical` slot — backwards relative to the class's own
documented convention.

**`reference/src/ptwt/packets.py:592-606`** — `WaveletPacket2D`'s
`_transform_fsdict_to_tuple_func`, wrapping `fswavedec2` (hit whenever
`mode != "boundary"` and `separable=True`):

```python
a_coeff, fsdict = fs_dict_data
return (
    a_coeff,
    WaveletDetailTuple2d(fsdict["ad"], fsdict["da"], fsdict["dd"]),
)
```
`fsdict["ad"]` (low-H, high-W → W-varying) goes to `horizontal`;
`fsdict["da"]` (high-H, low-W → H-varying) goes to `vertical` — the same
swap, independently duplicated.

**Correct assignment in both places:** `WaveletDetailTuple2d(hl, lh, hh)` /
`WaveletDetailTuple2d(fsdict["da"], fsdict["ad"], fsdict["dd"])`.

## Test gaps in `reference/tests/test_packets.py`

1. **`_compare_trees2`** (used by `test_2d_packets` and
   `test_boundary_matrix_packets2`) is the test that numerically compares
   every packet-tree coefficient between `pywt.WaveletPacket2D` and
   `ptwt.WaveletPacket2D` for the same image. It is parametrized over
   `wavelet_str`, `boundary`, `batch_size`, `transform_mode`,
   `multiple_transforms`, `axes` — but never `separable`. Its
   `WaveletPacket2D(...)` construction never passes `separable=`, so it
   silently always exercises the correct default (`separable=False`) and
   never touches the buggy path.
2. **`test_separable_conv_packets_2d`** is the only test that constructs
   `WaveletPacket2D(..., separable=True)`. It only checks a forward →
   `reconstruct()` round trip against the original signal. A self-consistent
   `h`/`v` swap is invisible to this check: `reconstruct()` reads back
   `self[node+"h"]` / `self[node+"v"]` and feeds them into `waverec2` in the
   same (already swapped) order used for decomposition, so the swap cancels
   out and the round trip still passes.

**Missing test:** `_compare_trees2` parametrized with `separable=[False, True]`,
threading the value into the `ptwt.WaveletPacket2D(...)` constructor calls.

## Implications for this repository

- `fbwp` is deliberately built to match `ptwt`'s separable-mode numeric
  output bit-for-bit (`CLAUDE.md`: "This library implements only the
  separable mode"). `fbwp` currently does so correctly — verified cell-by-cell
  against `ptwt` and in `tests/test_transform_2d_reference.cpp`.
- Because of that, `fbwp` **also** inherits the H/V swap. Its output order is
  **not** the PyWavelets standard: what this project's C++ code and docs
  currently label `'h'` (horizontal detail) actually contains the
  vertical-detail (W-varying) subband, and vice versa for `'v'`.
- `docs/output-format-2d.md` describes the *intended* (PyWavelets-standard)
  semantics — "H — Horizontal detail: varies rapidly along H... V — Vertical
  detail: varies rapidly along W" — but this does **not** match the actual
  current output of `fbwp`, since that output mirrors ptwt's swapped
  assignment. The doc is aspirational, not descriptive, until the fix lands.
- `tests/data/*.pt` (generated by `scripts/generate_reference_data.py` from
  `ptwt` with `separable=True`) currently encode the swapped convention.
  `fbwp`'s C++ tests pass today because they match `ptwt`'s buggy output, not
  because they match the true PyWavelets standard.

## Follow-up once the upstream fix lands

1. **Re-generate reference test data.** Bump the `ptwt` dependency to a
   version containing the fix, then re-run
   `python scripts/generate_reference_data.py` to regenerate every `.pt` file
   under `tests/data/` (1-D data is unaffected; only the 2-D `wpt_2D_*`
   fixtures encode the swap).
2. **Fix `fbwp`'s C++ implementation to match.** The H/V swap in this
   project's own output comes from `apply_matrix_along_rows` /
   `apply_matrix_along_cols` and `permute_subbands_2d` in `src/transform.cpp`
   applying the row-axis and column-axis analysis matrices in the order that
   currently matches ptwt's (buggy) assignment. This needs to be swapped to
   match the corrected upstream convention.
3. **Re-run `tests/test_transform_2d_reference.cpp`** (and the other 2-D
   reference tests) against the regenerated data to confirm `fbwp` now
   matches corrected `ptwt`/`pywt` output.
4. **Review `docs/output-format-2d.md`** once the fix is in — it should
   already describe the correct target state, but re-verify the worked
   examples (Haar level 1/2/3 grids) against actual C++ output rather than
   assuming they were already accurate.
