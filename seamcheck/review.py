"""Local-only imaging review. Profiles.csv contains means, never raw patches."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .grid import Mismatch


def unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-8:
        raise Mismatch("Degenerate section")
    return v / length


def section(positions, radius=52):
    """Straight CT plane. It is not warped onto the repaired sheet.

    Horizontal along the endpoint chord of row 20. Vertical normal to
    that chord and to the average along-row-index tangent. The projected
    centerline will in general be off-plane. Report this residual explicitly.
    """
    if positions.shape != (3, 41, 321) or not np.isfinite(positions).all():
        raise Mismatch("Unexpected strip shape")
    points = positions[:, 20, :].T
    start = points[0]
    delta = points - start
    u = unit(delta[-1])
    tangent = (positions[:, 30, :] - positions[:, 10, :]).mean(axis=1)
    v = unit(np.cross(u, tangent))
    w = unit(np.cross(u, v))
    along = delta @ u
    if np.any(np.diff(along) <= 0):
        raise Mismatch("Fold in CT section")
    cross = delta @ v
    off = delta @ w
    xs = np.linspace(0, along[-1], 321)
    ys = np.arange(-radius, radius + 1)
    xyz = (
        start[:, None, None]
        + u[:, None, None] * xs[None, None, :]
        + v[:, None, None] * ys[None, :, None]
    )
    return xyz, along / along[-1] * 320, cross + radius, off


def picture(values):
    a = np.asarray(values)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise Mismatch("Bad preview")
    image = Image.fromarray(np.clip(np.rint(a), 0, 255).astype("uint8"))
    raw = io.BytesIO()
    image.save(raw, format="PNG")
    return "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode()


def means(strip):
    if strip.shape != (41, 321):
        raise Mismatch("Bad profile dimensions")
    return np.mean(strip[:, :320].astype(float).reshape(41, 40, 8), axis=(0, 2))


def aggregate(path, patches):
    with Path(path).open("x", encoding="utf8", newline="") as out:
        wr = csv.writer(out, lineterminator="\n")
        wr.writerow(
            [
                "normalized_column",
                "offset_first",
                "offset_last",
                "bin_midpoint",
                "n",
                "published_mean",
                "resampled_mean",
            ]
        )
        for col, before, after, _ in patches:
            for b, (old, new) in enumerate(
                zip(means(before), means(after), strict=True)
            ):
                lo = 8 * b - 80
                wr.writerow(
                    [
                        col,
                        lo,
                        lo + 7,
                        lo + 3.5,
                        328,
                        round(float(old), 6),
                        round(float(new), 6),
                    ]
                )


STYLE = """<!doctype html><html lang="en"><head><title>Seamcheck · Paris cross-sections</title>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<style>body{margin:auto;max-width:880px;padding:3vw;background:#f5f6f8;color:#18283c;font:17px/1.48 system-ui}
section{background:#fff;border:1px solid #d1d7df;margin:32px 0;padding:3vw} h1,h2{line-height:1.16}h1{font-size:clamp(29px,4.5vw,44px)}
img,svg{display:block;width:100%} figure{margin:0 0 20px}figcaption{font-size:14px;margin:4px 0 14px}
summary{cursor:pointer}strong{color:#15556e} .frame{position:relative}svg{position:absolute;inset:0;pointer-events:none}
button,input{accent-color:#15556e} input:not(:checked)~.frame svg{display:none}
label,summary{display:inline-block;padding:4px;font-size:14px}footer{font-size:14px}</style></head><body>
<strong>PHercParis4 · June 2026 · w038–045</strong><h1>What lies under the missing columns?</h1>
<p>Each pair uses the same 321 × 41 window at layer 54. Both views use the full 0–255 gray scale. A missing object in the published Zarr array reads as zero. The new samples come from trilinear interpolation in the CT.</p>
<p>Brackets show the 160-pixel core. The straight section below each pair is a fixed plane through the endpoints of the middle row. Toggle the projected surface to inspect continuity. It can leave the plane, so check its maximum distance as well. Values are in CT voxels.</p>"""


def review(cache, out, patches, manifest):
    from .trace import CT, sample

    html = [STYLE]
    results = []
    for col, old, new, pos in patches:
        xyz, x, y, off = section(pos)
        plane, _ = sample(cache, CT, xyz[::-1], manifest)
        pts = " ".join(f"{xi:.3f},{yi:.3f}" for xi, yi in zip(x, y, strict=True))
        distance = float(np.max(np.abs(off)))
        results.append(
            {
                "normalized_col": col,
                "out_of_plane_max_voxels": distance,
                "out_of_plane_rms_voxels": float(np.sqrt(np.mean(off**2))),
            }
        )
        html.append(f"<section><h2>Column {int(col):,} · mesh row 1,200</h2>")
        for title, px in [
            ("Published surface", old),
            ("CT sampled on the repaired sheet", new),
        ]:
            html.append(
                f'<figure><div class="frame"><img alt="{title}" src="{picture(px)}">'
                '<svg viewBox="0 0 321 41" aria-hidden="true"><path d="M80 0v5 M80 36v5 M240 0v5 M240 36v5" '
                'stroke="#ffb33c" stroke-width="1.6"/></svg></div>'
                f"<figcaption>{title}</figcaption></figure>"
            )
        html.append(
            f'<input type="checkbox" id="p{col}" checked><label for="p{col}">Show surface projection</label>'
            f'<div class="frame"><img alt="Straight CT section" src="{picture(plane)}">'
            f'<svg viewBox="0 0 321 105" aria-hidden="true"><polyline points="{pts}" transform="translate(.5 .5)" '
            'fill="none" stroke="#ffae25" stroke-width=".7"/></svg></div>'
            f"<p>Straight CT section · maximum distance from plane {distance:.2f} voxels.</p></section>"
        )
    html.append(
        "<footer>For local review only. No ink or reading is inferred. Scans and surface volumes from the Vesuvius Challenge. See README for data citations and licenses.</footer></body></html>"
    )
    (out / "review.html").write_text("".join(html), encoding="utf8")
    (out / "sections.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
