"""Tools to reproduce the study or audit a local tifxyz pair."""

import argparse
import json
from pathlib import Path

from .grid import load_grid, repair, transfer4
from .study import save_copy, scan, study


def main():
    parser = argparse.ArgumentParser(prog="python -m seamcheck")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("scan", "study", "repair"):
        sub = modes.add_parser(mode)
        sub.add_argument(
            "--out",
            required=True,
            type=Path,
            help="New file (scan) or directory (study/repair)",
        )
        if mode in ("scan", "study"):
            sub.add_argument(
                "--cache",
                required=True,
                type=Path,
                help="Local folder for the public S3 objects",
            )
        if mode == "study":
            sub.add_argument(
                "--review",
                action="store_true",
                help="Enable CT checks and a local visual review page",
            )
            sub.add_argument(
                "--ct", action="store_true", help="Also sample three CT strips"
            )
            sub.add_argument(
                "--write-grids",
                action="store_true",
                help="Write local coordinate rasters",
            )
        if mode == "repair":
            sub.add_argument("normalized", type=Path)
            sub.add_argument("flattened", type=Path)
            sub.add_argument(
                "--native4",
                type=Path,
                help="Optional corresponding pixel-centered 4x native mesh",
            )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Refusing existing output path")
    if args.mode == "study":
        study(
            args.cache, args.out, args.write_grids, args.ct or args.review, args.review
        )
    elif args.mode == "scan":
        scan(args.cache, args.out)
    else:
        n = load_grid(args.normalized)
        f = load_grid(args.flattened)
        fixed, mask, audit = repair(n, f)
        if args.native4:
            out, gain, audit["native4"] = transfer4(n, fixed, load_grid(args.native4))
        save_copy(args.out / "normalized", fixed, mask)
        if args.native4:
            save_copy(args.out / "native-4x", out, gain)
        (args.out / "audit.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False) + "\n"
        )
        print("Restored", audit["restored"], "normalized vertices.")


if __name__ == "__main__":
    main()
