import csv

import numpy as np
import pytest

from seamcheck.grid import Mismatch
from seamcheck.review import aggregate, means, picture, section


def plane():
    y, x = np.mgrid[0:41, 0:321]
    return np.array([x + 10.0, y + 20.0, np.full_like(x, 60.0)])


def test_chord():
    coords = plane()
    coords[2, :, 20:80] += 7
    xyz, x, y, off = section(coords)
    np.testing.assert_allclose(x, np.arange(321))
    assert xyz.shape == (3, 105, 321)
    assert y[40] == 59 and not np.any(off)
    # A bump in the surface only moves the overlay. It cannot warp the plane.
    np.testing.assert_allclose(xyz, section(plane())[0])
    assert np.all(xyz[2, 52] == 60)


def test_off_plane():
    coords = plane()
    coords[1, :, 90] += 2.4
    _xyz, _x, _y, off = section(coords)
    assert np.abs(off).max() == pytest.approx(2.4)


def test_bad_plane():
    coords = plane()
    coords[0, :, 180] -= 4
    with pytest.raises(Mismatch):
        section(coords)
    with pytest.raises(Mismatch):
        section(plane()[:, :2])
    with pytest.raises(Mismatch):
        section(np.ones_like(plane()))
    with pytest.raises(Mismatch):
        picture(np.full((2, 2), np.nan))


def test_mean_only(tmp_path):
    _y, x = np.mgrid[0:41, 0:321]
    raw = x.astype(float)
    raw[:, -1] = 10000
    np.testing.assert_allclose(means(raw), np.arange(40) * 8 + 3.5)
    csv_file = tmp_path / "aggregate.csv"
    aggregate(csv_file, [(1168, raw, 2 * raw, plane())])
    with csv_file.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    assert int(rows[-1]["offset_last"]) == 239
    assert int(rows[-1]["n"]) == 328
    assert float(rows[-1]["resampled_mean"]) == 631.0
    with pytest.raises(FileExistsError):
        aggregate(csv_file, [])
