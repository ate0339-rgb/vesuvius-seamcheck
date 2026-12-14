"""Check a local run against the published aggregate results and local flag lists."""

import argparse
import csv
import json
import math
from pathlib import Path

REFERENCE = Path(__file__).parent / "results" / "metrics.json"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def compare(ref, got, location="root"):
    """Pins the input hashes too. Allow only tiny last-place floating differences."""
    require(type(ref) is type(got), f"Unexpected type at {location}")
    if isinstance(ref, dict):
        require(ref.keys() == got.keys(), f"Different fields at {location}")
        for k in ref:
            compare(ref[k], got[k], f"{location}.{k}")
    elif isinstance(ref, list):
        require(len(ref) == len(got), f"Different length at {location}")
        for i, (a, b) in enumerate(zip(ref, got, strict=True)):
            compare(a, b, f"{location}[{i}]")
    elif isinstance(ref, float):
        require(
            math.isclose(ref, got, abs_tol=1e-7, rel_tol=1e-9),
            f"Numeric difference at {location}",
        )
    else:
        require(ref == got, f"Different value at {location}")


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def check_rows(out, spacing, july):
    ids = set()
    unusual = {}
    no_context = closer = equal = peak = isolated_peak = 0
    maximum = 0.0
    peak_anchors = None
    peak_row, peak_col = july["worst_june_rc"]
    for row in read_csv(out / "runs.csv"):
        key = (int(row["row"]), int(row["start"]))
        require(key not in ids, "Duplicate run")
        ids.add(key)
        if key[0] == peak_row and key[1] <= peak_col < key[1] + 8:
            peak_anchors = {
                "start": key[1],
                "left": float(row["left_distance"]),
                "right": float(row["right_distance"]),
            }
            require(
                float(row["source_max"]) == july["all_repaired"]["max"],
                "Peak run mismatch",
            )
        if row["path_ratio"]:
            z = float(row["path_ratio"])
            require(
                math.isclose(z, float(row["mean_step"]) / float(row["flank_step"])),
                "Incorrect spacing",
            )
            if z < 0.90 or z > 1.10:
                unusual[key] = z
        else:
            no_context += 1
            require(not row["flank_step"], "Missing spacing ratio")
        s, c = float(row["source_mean"]), float(row["chord_mean"])
        m = float(row["source_max"])
        maximum = max(maximum, m)
        require(0 <= s <= m + 1e-9 and c >= 0 and math.isfinite(c), "Bad run distances")
        closer += s < c
        equal += s == c
        peak += m > 40
        isolated_peak += (
            m > 40
            and max(float(row["left_distance"]), float(row["right_distance"])) <= 10
        )
    require(
        len(ids) == july["paired_runs"] == spacing["complete_runs"], "Run count differs"
    )
    require(
        no_context == spacing["complete_runs_without_full_context"],
        "Flank coverage differs",
    )
    require(
        closer == july["runs_source_closer"] and equal == july["runs_equal"],
        "Paired comparison differs",
    )
    require(peak == july["runs_peak_above_40"], "Peak run count differs")
    require(
        isolated_peak == july["runs_peak_above_40_both_endpoints_within_10"],
        "Control count differs",
    )
    flags = list(read_csv(out / "unusual-spacing.csv"))
    require(
        len(flags) == len(unusual) == spacing["outside_ten_percent"],
        "Spacing flag count differs",
    )
    require(
        {(int(r["row"]), int(r["start"])): float(r["path_ratio"]) for r in flags}
        == unusual,
        "Spacing flags differ",
    )
    large = list(read_csv(out / "large-distance.csv"))
    lookup = {(int(r["row"]), int(r["column"])): float(r["distance"]) for r in large}
    require(
        len(large) == len(lookup) == july["distance_bins"]["40"],
        "Distance flag count differs",
    )
    require(
        all(v > 40 and math.isfinite(v) for v in lookup.values()), "Unexpected flag"
    )
    require(peak_anchors == july["worst_run_anchors"], "Peak anchors differ")
    require(maximum <= july["all_repaired"]["max"], "Unexpected run peak")
    require(
        lookup[tuple(july["worst_june_rc"])]
        == max(lookup.values())
        == july["all_repaired"]["max"],
        "Peak differs",
    )


def check(out):
    data = json.loads((out / "metrics.json").read_text())
    compare(json.loads(REFERENCE.read_text()), data)
    check_rows(out, data["spacing"], data["july_main"])
    print("Matched the 12 input hashes, aggregate metrics, run counts and flag checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    check(parser.parse_args().out)
