"""Draw the 82 held-out comparisons using only the released aggregate JSON."""

import argparse
import json
import math
from html import escape
from pathlib import Path
from statistics import median


def plot(data):
    controls = data["controls"]
    rows = controls["by_window"]
    if len(rows) != 82 or len({(v["offset"], v["column"]) for v in rows}) != 82:
        raise ValueError("Expected 82 distinct control windows")
    count = {}
    for row in rows:
        key = (row["offset"], row["column"])
        if key[0] not in (-5, 5):
            raise ValueError("Unexpected holdout offset")
        for method in ("chord", "source"):
            v = row[method]
            if v["pixels"] != 6400 or not 0 <= v["exact"] <= v["pixels"]:
                raise ValueError("Invalid window totals")
        count[key] = tuple(
            row[m]["pixels"] - row[m]["exact"] for m in ("source", "chord")
        )
    values = sorted(count.values(), key=lambda pair: pair[1])
    source, chord = zip(*values)
    if max(chord) > 2200 or any(a >= b for a, b in values):
        raise ValueError("Revisit the reference chart and wording for other datasets")
    for v, m in [(source, "source"), (chord, "chord")]:
        if (
            controls[m]["pixels"] != 6400 * 82
            or sum(v) != 6400 * 82 - controls[m]["exact"]
        ):
            raise ValueError("Aggregate mismatch")
    ink, muted, teal, copper = "#142e46", "#455c72", "#006D64", "#a7441c"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="535" viewBox="0 0 1100 535" role="img" aria-labelledby="t d">',
        '<title id="t">Replaying published 3D ink scores on intact strips of PHercParis4</title>',
        f'<desc id="d">In each of the 82 windows, the source replay differs at fewer pixels than the chord. Totals are {sum(source):,} and {sum(chord):,} of 524,800. Each of the two points in a pair counts unequal pixel values in one window. The vertical axis uses log10 of one plus the count.</desc>',
        '<rect width="1100" height="535" rx="16" fill="#fafcfe"/>',
        '<g font-family="system-ui, Arial, sans-serif">',
    ]

    def txt(x, y, s, size=17, fill=ink, wt=450, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{wt}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x1, y1, x2, y2, col, width=1):
        parts.append(
            f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" stroke="{col}" stroke-width="{width}"/>'
        )

    txt(39, 39, "PHercParis4   /   June 23   /   w038–045", 16, muted, 650)
    txt(
        39,
        78,
        "How closely does each repair reproduce published ink scores?",
        29,
        ink,
        700,
    )
    txt(
        39,
        110,
        "Each pair shows a single held-out window of 6,400 pixels. A lower count means closer agreement.",
        18,
    )
    for i, seq in enumerate((source, chord)):
        color = [teal, copper][i]
        x = 40 + i * 520
        txt(x, 151, ["●   Source replay", "◆   Straight chord"][i], 20, color, 700)
        txt(
            x,
            178,
            f"{sum(seq):,} differences in total   ·   median {median(seq):g} per window",
            17,
            ink,
            500,
        )
    left, right = 111, 1051

    def height(n):
        return 428 - 205 * math.log10(n + 1) / math.log10(2201)

    txt(39, 209, "Pixels with a different score", 15, muted, 550)
    for tick in (0, 1, 3, 10, 30, 100, 300, 1000, 2000):
        yp = height(tick)
        line(left - 8, yp, right + 8, yp, "#cad7e2")
        txt(left - 20, round(yp + 5), f"{tick:,}", 15, muted, 450, "end")
    for i, (a, b) in enumerate(values):
        x = left + (right - left) * i / (len(values) - 1)
        y1, y2 = height(a), height(b)
        line(x, y1, x, y2, "#a1b4c4", 1.35)
        parts.append(f'<circle cx="{x:.1f}" cy="{y1:.1f}" r="3.8" fill="{teal}"/>')
        parts.append(
            f'<path d="M{x:.1f} {y2 - 4.6:.1f}l4.6 4.6 -4.6 4.6 -4.6 -4.6Z" fill="{copper}"/>'
        )
    txt(left, 457, "1", 15, muted, 500, "middle")
    txt(right, 457, "82", 15, muted, 500, "middle")
    txt(
        570,
        458,
        "Windows ordered by the straight chord count",
        16,
        muted,
        560,
        "middle",
    )
    txt(
        39,
        493,
        "Vertical scale uses log₁₀(count + 1). Both repairs use the same 128-row block of the same model.",
        16,
        muted,
    )
    txt(
        39,
        517,
        "Only intact windows have a reference. Agreement measures score replay. Letter legibility remains untested.",
        16,
        muted,
    )
    return "\n".join(parts + ["</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = json.loads(
        (Path(__file__).parent / "results" / "projection.json").read_text()
    )
    result = plot(data)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(result)
