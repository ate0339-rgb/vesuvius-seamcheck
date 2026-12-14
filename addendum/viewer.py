"""Check the projection files and build a private, offline comparison page."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from addendum.check import compare
from addendum.projection import CORE, errors, score_stats
from addendum.validate import require

HERE = Path(__file__).parent


def check_windows(folder):
    record = json.loads((folder / "projection.json").read_text())
    known = json.loads((HERE / "results" / "projection.json").read_text())
    require(
        known["input_sha256"] == record["input_sha256"],
        "The projection input hashes differ",
    )
    with np.load(folder / "windows.npz", allow_pickle=False) as f:
        before = f["before"]
        after = f["after"]
        columns = f["columns"]
    require(
        before.shape == after.shape == (43, 128, 256)
        and before.dtype == after.dtype == np.uint8,
        "Unexpected panel format",
    )
    require(
        columns.tolist() == [row["column"] for row in known["by_column"]],
        "Window order has changed",
    )
    for arrays, report in [
        ((before, after), record),
        *zip(zip(before, after, strict=True), record["by_column"], strict=True),
    ]:
        a, b = arrays
        compare(report["before"], score_stats(a[..., CORE]))
        compare(report["after"], score_stats(b[..., CORE]))
        compare(report["flanks"], errors(a[..., ~CORE], b[..., ~CORE]))
    checks = record["controls"]
    rows = checks["by_window"]
    require(len(rows) == checks["windows"] == 82, "Incomplete projection test")
    require(
        sum(r["source"]["mae"] < r["chord"]["mae"] for r in rows)
        == checks["lower_mae"],
        "MAE count mismatch",
    )
    for kind in ("source", "chord"):
        for k in ("pixels", "exact", "absolute_error_sum"):
            require(
                sum(r[kind][k] for r in rows) == checks[kind][k],
                "Inconsistent window summary",
            )
    return columns, before, after, record, known


def write_page(folder, ko=False):
    columns, before, after, record, known = check_windows(folder)
    try:
        compare(known, record)
    except ValueError as e:
        print(
            "Recomputed panels are internally consistent but differ from the archived platform.",
            str(e),
        )
    else:
        print(
            "Input hashes, panel summaries and held-out comparisons match the archived run."
        )
    template = (HERE / "viewer.html").read_text()
    payload = {
        "cols": columns.tolist(),
        "first": record["first_row"],
        "panels": [
            [base64.b64encode(m.tobytes()).decode("ascii") for m in pair]
            for pair in zip(before, after, strict=True)
        ],
        "flanks": record["flanks"],
        "test": {k: v for k, v in record["controls"].items() if k != "by_window"},
    }
    require(template.count("__RESULTS__") == 1, "Template error")
    page = template.replace(
        "__RESULTS__", json.dumps(payload, separators=(",", ":"))
    ).replace("__LANG__", "ko" if ko else "en")
    output = folder / ("review-ko.html" if ko else "review.html")
    with output.open("x", encoding="utf8") as f:
        f.write(page)
    print("Wrote", output.name, "for local use only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ko", action="store_true")
    args = parser.parse_args()
    write_page(args.folder, args.ko)
