"""Generate a self-contained four-plane CT review locally. Never auto-publish it."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from addendum.check import compare
from addendum.validate import require

from tracks.sections import HEIGHT, LABELS, WIDTH

HERE = Path(__file__).resolve().parent


def encode(folder, ref):
    results = json.loads((folder / "sections.json").read_text())
    compare(ref, results)
    rows = results["sections"]
    require(tuple(r["key"] for r in rows) == LABELS, "Unexpected inspection plan")
    with np.load(folder / "sections.npz", allow_pickle=False) as z:
        require(set(z.files) == set(LABELS), "Missing cross section")
        for row in rows:
            g = z[row["key"]]
            require(
                g.dtype == np.uint8 and g.shape == (HEIGHT, WIDTH),
                "Unexpected CT array",
            )
            buf = g.tobytes()
            require(
                hashlib.sha256(buf).hexdigest() == row["sha256"], "CT hash mismatch"
            )
            row["data"] = base64.b64encode(buf).decode("ascii")
    return rows


def write(folder, ko=False):
    rows = encode(folder, json.loads((HERE / "results" / "sections.json").read_text()))
    page = (HERE / "viewer.html").read_text()
    encoded = json.dumps(rows, ensure_ascii=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    require(
        page.count("SEAMCHECK_DATA") == 1 and page.count('lang="en"') == 1,
        "Invalid viewer template",
    )
    page = page.replace("SEAMCHECK_DATA", encoded)
    if ko:
        page = page.replace('lang="en"', 'lang="ko"')
    dest = folder / ("review-ko.html" if ko else "review.html")
    with dest.open("x", encoding="utf-8") as f:
        f.write(page)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--ko", action="store_true")
    opt = cli.parse_args()
    print(write(opt.folder, opt.ko))
