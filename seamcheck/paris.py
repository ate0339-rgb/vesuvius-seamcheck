"""Reproduce just PHercParis4 w038–045 (June 23). Default: six planes, no CT."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from .grid import Mismatch, holdout, load_grid, repair, transfer4
from .study import FLAT, HIGH, NORM, PARIS, digest, fetch, save_copy

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _plane(cache, key, expected, offline):
    """Verify both pre-existing and new objects before decoding any TIFF."""
    path = cache / key
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Offline cache is missing {key}")
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = fetch(Path(temp), key)
            if digest(staged) != expected:
                raise Mismatch(f"Download SHA-256 mismatch for {key}")
            try:
                os.link(staged, path)
            except FileExistsError:
                pass  # Another invocation may have installed the same plane.
    if digest(path) != expected:
        raise Mismatch(f"Cache SHA-256 mismatch for {key}. Try a new cache.")


def _check(actual, reference, fields):
    for key in fields:
        if actual[key] != reference[key]:
            raise Mismatch(f"Unexpected {key} for the pinned June grid")


def _save(directory, coordinates, edited):
    save_copy(directory, coordinates, edited)  # Verifies each float32 plane on disk.
    mask = tifffile.imread(directory / "edited.tif")
    if mask.dtype != np.uint8 or not np.array_equal(mask, edited):
        raise Mismatch("Edit mask differs after writing to disk")


def run(cache, *, native4=False, offline=False, out=None):
    if out is not None and (out.exists() or out.is_symlink()):
        raise FileExistsError("Choose a new output directory")
    if out is not None and (
        out.resolve() == cache.resolve()
        or cache.resolve() in out.resolve().parents
        or out.resolve() in cache.resolve().parents
    ):
        raise ValueError("Choose separate, non-nested output and cache directories")
    refs = json.loads((RESULTS / "checksums.json").read_text())
    reference = json.loads((RESULTS / "audit.json").read_text())["PHercParis4"]
    prefixes = [PARIS + NORM, PARIS + FLAT] + ([HIGH] if native4 else [])
    inputs = {}
    for prefix in prefixes:
        for axis in "xyz":
            key = prefix + axis + ".tif"
            _plane(cache, key, refs[key], offline)
            inputs[key] = refs[key]

    norm = load_grid(cache / prefixes[0])
    flat = load_grid(cache / prefixes[1])
    fixed, mask, stats = repair(norm, flat)
    _check(
        stats,
        reference,
        (
            "verified_vertices",
            "columns",
            "restored",
            "positions_left_outside_rule",
            "retained_unchanged",
        ),
    )
    test = holdout(norm, flat, stats["columns"])
    _check(test, reference["holdout"], ("tested_columns", "hidden", "recovered"))
    if not stats["retained_unchanged"] or test["hidden"] != test["recovered"]:
        raise Mismatch("Retention or holdout coverage check failed")
    for key in ("source_copy_error", "linear_midpoint_error"):
        if abs(test[key]["p95"] - reference["holdout"][key]["p95"]) > 1e-6:
            raise Mismatch(f"Unexpected {key} on held-out controls")
    result = {"input_sha256": inputs, "normalized": stats, "holdout": test}
    if native4:
        high, gain, h = transfer4(norm, fixed, load_grid(cache / HIGH))
        _check(
            h,
            reference["hires"],
            (
                "verified_vertices",
                "restored",
                "after",
                "mask_mismatches",
                "retained_unchanged",
            ),
        )
        if not h["retained_unchanged"]:
            raise Mismatch("4x retention check failed")
        result["native4"] = h

    # Serialize before creating the destination. The audit file marks completion.
    report = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if out is not None:
        out.mkdir(exist_ok=False, parents=True)
        _save(out / "normalized", fixed, mask)
        if native4:
            _save(out / "native-4x", high, gain)
        with TemporaryDirectory(dir=out) as tmp:
            staged = Path(tmp) / "audit.json"
            with staged.open("x", encoding="utf-8") as f:
                f.write(report)
                f.flush()
                os.fsync(f.fileno())
            os.link(staged, out / "audit.json")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Public data cache (default: temporary)")
    p.add_argument("--offline", action="store_true", help="Read only from --cache")
    p.add_argument(
        "--native4",
        action="store_true",
        help="Check the June 4x release too (252 MiB extra)",
    )
    p.add_argument("--out", type=Path, help="Write review copies to a new directory")
    args = p.parse_args()
    if args.offline and args.cache is None:
        p.error("--offline requires --cache")

    def check(cache):
        return run(cache, offline=args.offline, native4=args.native4, out=args.out)

    if args.cache is None:
        with TemporaryDirectory() as temp:
            result = check(Path(temp))
    else:
        result = check(args.cache)
    s = result["normalized"]
    t = result["holdout"]
    print(
        f"Verified {len(result['input_sha256'])} TIFFs. PHercParis4 June 23, w038–045."
    )
    print(
        f"Normalized grid: {len(s['columns'])} columns, {s['restored']:,} restored, "
        f"{s['verified_vertices']:,} original valid vertices unchanged."
    )
    print(
        f"Known controls: {t['recovered']:,}/{t['hidden']:,} recovered. P95 XYZ error "
        f"{t['source_copy_error']['p95']:.6f} vs {t['linear_midpoint_error']['p95']:.6f} "
        "(midpoint), in normalized grid coordinate units."
    )
    if args.native4:
        h = result["native4"]
        print(
            f"June 4x grid: {h['restored']:,} restored, {h['verified_vertices']:,} "
            f"unchanged, {h['after']:,} valid in total."
        )
    print(
        "This test measures coordinate recovery on known samples. Check the sheet in the CT before tracing."
    )
    if args.out is not None:
        print(f"Review copies and audit: {args.out}")


if __name__ == "__main__":
    main()
