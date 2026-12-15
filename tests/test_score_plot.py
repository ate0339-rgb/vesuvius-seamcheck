"""The chart must match the public window data without any external assets."""

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from addendum.score_plot import plot

BASE = Path(__file__).resolve().parents[1] / "addendum" / "results"


@pytest.fixture
def results():
    return json.loads((BASE / "projection.json").read_text())


def test_figure(results):
    svg = plot(results)
    assert svg == (BASE / "holdout.svg").read_text(encoding="utf-8")
    for method, total in (("source", 92), ("chord", 40639)):
        records = results["controls"]["by_window"]
        assert sum(6400 - row[method]["exact"] for row in records) == total
        assert f"{total:,} differences in total" in svg
    root = ElementTree.fromstring(svg)
    assert len(root.findall(".//{*}circle")) == 82
    paths = root.findall(".//{*}path")
    assert sum(p.get("fill") == "#a7441c" for p in paths) == 82
    assert sum(p.get("stroke") == "#a1b4c4" for p in paths) == 82
    assert sum(p.get("stroke") == "#cad7e2" for p in paths) == 9
    for node in root.iter():
        assert node.tag.split("}")[-1] in {
            "svg",
            "title",
            "desc",
            "g",
            "line",
            "text",
            "circle",
            "rect",
            "path",
        }
        assert not any("href" in a or a.startswith("on") for a in node.attrib)


def test_no_duplicate_windows(results):
    windows = results["controls"]["by_window"]
    windows[0] = windows[1]
    with pytest.raises(ValueError, match="distinct"):
        plot(results)


def test_reject_stale_aggregate(results):
    results["controls"]["source"]["exact"] -= 1
    with pytest.raises(ValueError, match="Aggregate"):
        plot(results)


@pytest.mark.parametrize(
    "field,value", [("pixels", 6399), ("exact", -1), ("exact", 6401)]
)
def test_out_of_bounds(results, field, value):
    results["controls"]["by_window"][0]["source"][field] = value
    with pytest.raises(ValueError, match="totals"):
        plot(results)


def test_new_result_needs_a_new_caption(results):
    row = results["controls"]["by_window"][0]
    row["source"]["exact"] = row["chord"]["exact"]
    with pytest.raises(ValueError, match="wording"):
        plot(results)
