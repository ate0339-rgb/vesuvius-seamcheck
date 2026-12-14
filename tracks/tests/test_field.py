import copy

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from tracks.field import (
    META,
    check_boxes,
    compare,
    field_samples,
    formats,
    stripes,
    summarize,
)
from tracks.sections import HEIGHT, WIDTH, plane


class Fake:
    def __init__(self):
        self.data = np.random.default_rng(715).integers(
            0, 256, size=(128, 128, 128), dtype=np.uint8
        )
        self.calls = set()

    def block(self, k):
        self.calls.add(k)
        return self.data[tuple(slice(int(i) * 64, (int(i) + 1) * 64) for i in k)]


def test_gather_all_boundaries():
    vol = Fake()
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [63.5, 63.5, 63.5],
            [63.2, 63.4, 63.7],
            [64.0, 64.0, 64.0],
            [1.5, 1.4, 0.5],
            [126.9, 126.4, 126.4],
        ]
    )
    pts = np.vstack((pts, np.random.default_rng(924).uniform(0, 127, size=(232, 3))))
    out = field_samples(vol, 8 * pts, shape=vol.data.shape)
    assert len(vol.calls) == 8
    ref = map_coordinates(vol.data, pts[:, ::-1].T, order=1, output=np.float64) / 255
    assert np.allclose(out[:, 1], ref, rtol=0, atol=1e-12)
    assert np.array_equal(
        out[:, 0], vol.data[tuple(np.rint(pts[:, ::-1]).astype(int).T)] / 255.0
    )


@pytest.mark.parametrize("value", [-1, 8 * 127, 8 * 128, float("nan")])
def test_no_padding(value):
    with pytest.raises(ValueError):
        field_samples(Fake(), np.array([[value, 1.0, 1.0]]), shape=(128,) * 3)


def test_monotone_boxes():
    vol = Fake()
    vol.data[:] = np.arange(128, dtype=np.uint8) * 2
    a = np.array([[1.1, 5.0, 10.0]])
    b = np.array([[70.1, 2.1, 4.1]])
    r = check_boxes(vol, [(a * 8, (a + 0.2) * 8), (b * 8, (b + 0.3) * 8)])
    assert r["nearest"]["up_across_half"] == 1
    u, w = r["linear_bounds"]["source_minus_chord_mean_range"]
    assert u < 138.0 / 255 < w and w - u < 0.01


def test_ambiguous_cells():
    a = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="Ambiguous"):
        check_boxes(Fake(), [(a, a + 8)] * 2)


def test_stripe_lookup():
    assert np.array_equal(
        stripes(np.array([10, 16, 17, 22, 29]), [3, 6]), [10, 10, 10, 22, 22]
    )
    for v in (9, 18, 21, 30):
        with pytest.raises(ValueError):
            stripes(np.array([v]), [3, 6])


def test_stripe_means():
    a = np.array([[0.4, 0.8], [0.1, 0.33], [0.9, 0.91], [0.22, 0.5]])
    b = np.array([[0.5, 0.6], [0.36, 0.32], [0.9, 0.89], [0.2, 0.53]])
    idx = np.array([1, 1, 1, 2])
    out, rows = summarize([a, b], idx, np.array([1, 0, 0, 1], bool))
    assert len(rows) == 4
    assert np.isclose(out["nearest"]["mean_gain_without_one_stripe"][0], -0.02)
    assert out["nearest"]["positive_mean_stripes"] == 1
    assert out["nearest"]["all"]["up_across_half"] == 1
    assert out["trilinear"]["over_fifty_um"]["at_least_half"] == [2, 2]


def test_named_thresholds():
    u = np.array([0.9, 0.49, 0.51, 0.5, 0.3])
    v = np.array([0.3, 0.50, 0.25, 0.5, 0.49])
    stats = compare(u, v)
    assert stats["at_least_half"] == [3, 2]
    assert stats["up_across_half"] == 1
    assert stats["down_across_half"] == 2
    assert stats["below_point_three"] == [0, 1]


def test_metadata_contract():
    attrs = {
        "multiscales": [
            {
                "axes": [{"name": k} for k in "zyx"],
                "name": "cos",
                "datasets": [
                    {
                        "path": "3",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [8] * 3}
                        ],
                    }
                ],
            }
        ]
    }
    formats(META, attrs)
    bumped = copy.deepcopy(META)
    bumped["chunks"][2] = 63
    with pytest.raises(ValueError):
        formats(bumped, attrs)
    attrs["multiscales"][0]["axes"].reverse()
    with pytest.raises(ValueError):
        formats(META, attrs)


def test_true_cross_section():
    p = np.zeros((10, 3))
    p[:, 0] = np.arange(10) * 20
    p[:, 1] = 500
    p[:, 2] = 150
    p[3, 1] += 4
    p[3, 2] += 3
    coords, xy = plane(p, 3)
    assert coords.shape == (3, HEIGHT, WIDTH)
    assert np.allclose(coords[:, HEIGHT // 2, WIDTH // 2], [150, 500, 90])
    assert np.allclose(coords[:, HEIGHT // 2 - 5, WIDTH // 2 - 30], p[3, ::-1])
    assert np.allclose(xy[3], [WIDTH // 2 - 30, HEIGHT // 2 - 5])
    assert np.allclose(np.linalg.norm(np.diff(coords, axis=2), axis=0), 1.0)
    assert np.allclose(np.linalg.norm(np.diff(coords, axis=1), axis=0), 1.0)


def test_degenerate_and_clipped():
    p = np.zeros((10, 3))
    with pytest.raises(ValueError):
        plane(p, 4)
    p[:, 2] = np.arange(10) * 20.0
    with pytest.raises(ValueError):
        plane(p, 4)
    p[4, 0] = 200
    with pytest.raises(ValueError):
        plane(p, 4)
