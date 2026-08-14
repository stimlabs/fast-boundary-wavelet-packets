"""Compare two benchmark_implementations.py result JSONs (e.g. old master vs a feature branch)."""

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def result_key(result: dict) -> tuple[str, tuple[int, ...]]:
    return result["wavelet"], tuple(result["input_shape"])


def warn_on_config_mismatch(baseline: dict, new: dict) -> None:
    baseline_config, new_config = baseline["config"], new["config"]
    for key in ("batch_size", "dtype", "device", "orth_method"):
        if baseline_config.get(key) != new_config.get(key):
            print(
                f"warning: config mismatch for '{key}': "
                f"baseline={baseline_config.get(key)!r} new={new_config.get(key)!r}"
            )


def main(
    baseline_file: Path, new_file: Path, baseline_name: str | None, new_name: str | None,
    output_file: Path | None,
) -> None:
    baseline, new = load(baseline_file), load(new_file)
    baseline_name = baseline_name or baseline_file.stem
    new_name = new_name or new_file.stem

    print(f"{baseline_name} ({baseline_file!s}):")
    print(f"  commit: {baseline.get('git_commit')}")
    print(f"  python: {baseline.get('python_version')}   torch: {baseline.get('torch_version')}")
    print(f"{new_name} ({new_file!s}):")
    print(f"  commit: {new.get('git_commit')}")
    print(f"  python: {new.get('python_version')}   torch: {new.get('torch_version')}")
    print()
    warn_on_config_mismatch(baseline, new)
    print()

    new_by_key = {result_key(r): r for r in new["results"]}

    hdr = (
        f"{'wavelet':<10} {'shape':>12} {'level':>5} "
        f"{baseline_name + ' fbwp':>14} {new_name + ' fbwp':>14} "
        f"{'ratio':>8} {'match(base/new)':>16}"
    )
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)

    comparisons: list[dict] = []

    for baseline_result in baseline["results"]:
        key = result_key(baseline_result)
        new_result = new_by_key.get(key)
        if new_result is None:
            wavelet, shape = key
            shape_str = "x".join(map(str, shape))
            print(f"{wavelet:<10} {shape_str:>12} {'':>5} {'(no new run)':>14}")
            continue

        wavelet, shape = key
        shape_str = "x".join(map(str, shape))
        baseline_median = baseline_result["fbwp"]["median_s"]
        new_median = new_result["fbwp"]["median_s"]
        ratio = baseline_median / new_median if new_median > 0 else float("inf")

        comparisons.append({
            "wavelet": wavelet,
            "input_shape": list(shape),
            "baseline_fbwp_median_s": baseline_median,
            "new_fbwp_median_s": new_median,
            "ratio": ratio,
            "baseline_match": baseline_result["match"],
            "new_match": new_result["match"],
        })

        print(
            f"{wavelet:<10} {shape_str:>12} {baseline_result['max_level']:>5} "
            f"{baseline_median * 1e3:>13.2f}ms {new_median * 1e3:>13.2f}ms "
            f"{ratio:>7.2f}x "
            f"{'OK' if baseline_result['match'] else 'FAIL':>4}/{'OK' if new_result['match'] else 'FAIL':<4}"
        )

    print(sep)

    if output_file is not None:
        with output_file.open("w") as f:
            json.dump({
                "baseline_name": baseline_name,
                "new_name": new_name,
                "baseline_file": str(baseline_file),
                "new_file": str(new_file),
                "baseline_commit": baseline.get("git_commit"),
                "new_commit": new.get("git_commit"),
                "comparisons": comparisons,
            }, f, indent=2)
        print(f"comparison saved to {output_file!s}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare two benchmark_implementations.py result JSONs",
    )
    parser.add_argument(
        "baseline_file", type=Path,
        help="path to the baseline (e.g. old master) result JSON",
    )
    parser.add_argument(
        "new_file", type=Path,
        help="path to the new (e.g. feature branch) result JSON",
    )
    parser.add_argument(
        "--names", nargs=2, metavar=("BASELINE_NAME", "NEW_NAME"), default=None,
        help="display names for baseline and new; default: file stems",
    )
    parser.add_argument(
        "--output-file", "-O", type=Path, default=None,
        help="path to save the comparison as JSON (default: no save)",
    )

    args = parser.parse_args()
    baseline_name, new_name = args.names if args.names is not None else (None, None)
    main(args.baseline_file, args.new_file, baseline_name, new_name, args.output_file)
