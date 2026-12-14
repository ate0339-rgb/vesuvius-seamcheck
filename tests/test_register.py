import numpy as np
import pytest

from seamcheck.grid import Mismatch, valid
from seamcheck.register import FixedToMoving, chain, inside, register


def record():
    return {
        "schema_version": "1.3.0",
        "transformation_matrix": [[2, 0, 0, 2], [0, 2, 0, 4], [0, 0, 2, 6]],
        "deformation": {
            "model": "thin-plate-spline",
            "kernel": "-r",
            "inverse": {
                "centre": [0, 0, 0],
                "scale": 2,
                "affine": [[0.5, 0.5, 0.5], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                "control_points": [[0, 0, 0], [0, 1, 1], [1, 1, 0], [1, 0, 1]],
                "weights": [[0, 0, 0] for _ in range(4)],
            },
        },
    }


def test_inverse_and_chain():
    d = record()
    d["deformation"]["inverse"]["weights"][0] = [1, 0, 0]
    mapping = FixedToMoving(d)
    np.testing.assert_allclose(mapping([[6, 8, 0]]), [[-2.5, 2.5, -2.5]])
    maps = [FixedToMoving(record())] * 2
    np.testing.assert_allclose(chain([[12, 16, 20]], maps), [[2.25, 1.75, 1.25]])
    assert inside(
        np.array([[5, 4, 3], [6, 4, 3], [5, 3, 4], [3, 5, 3]]), [4, 5, 6]
    ).tolist() == [True, False, False, False]


@pytest.mark.parametrize(
    "bad", ["kernel", "scale", "matrix", "weight", "centre", "poly"]
)
def test_reject_invalid_mapping(bad):
    d = record()
    inv = d["deformation"]["inverse"]
    if bad == "kernel":
        d["deformation"]["kernel"] = "r"
    elif bad == "scale":
        inv["scale"] = 0
    elif bad == "matrix":
        d["transformation_matrix"][0][0] = 0
    elif bad == "weight":
        inv["weights"][0][0] = np.nan
    elif bad == "centre":
        inv["centre"].append(1)
    elif bad == "poly":
        inv["affine"].pop()
    with pytest.raises(Mismatch):
        FixedToMoving(d)


def example():
    q = np.full((12, 6, 3), 12, dtype="f4")
    q[3, 1, 2] = 70
    broken = q.copy()
    broken[2:4, 1] = -1
    m = FixedToMoving(record())
    release = broken.copy()
    release[valid(broken)] = m(broken[valid(broken)])
    return broken, q, release, [m], [25, 25, 25]


def test_repair_only_inside():
    b, f, t, m, s = example()
    out, edits, report = register(b, f, t, m, s)
    assert edits.sum() == 1 and edits[2, 1] and not edits[3, 1]
    assert report["restored"] == report["outside_scan_skipped"] == 1
    assert report["verified_vertices"] == 70
    np.testing.assert_array_equal(out[~edits].view("u4"), t[~edits].view("u4"))
    assert (out[3, 1] == -1).all()
    np.testing.assert_allclose(out[2, 1], [5.5, 4.5, 3.5])


@pytest.mark.parametrize(
    "why", ["release", "mask", "old", "maps", "shape", "no_reference"]
)
def test_preflight(why):
    b, f, t, m, s = example()
    if why == "release":
        t[0, 0, 0] += 0.1
    elif why == "mask":
        t[3, 1] = 10
    elif why == "old":
        f[0, 0, 1] += 0.2
    elif why == "maps":
        m = []
    elif why == "shape":
        s = [100, 0, 20]
    elif why == "no_reference":
        b.fill(-1)
        t.fill(-1)
    with pytest.raises(Mismatch):
        register(b, f, t, m, s)
