"""Small, network-free test of the pinned Paris workflow, including the 4x export."""

import hashlib
import json
import sys

import numpy as np
import pytest
import tifffile

from seamcheck import paris
from seamcheck.grid import Mismatch, expand_mask, load_grid, sample4, valid


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    def block(*args, **kwargs):
        pytest.fail("Unexpected download")

    monkeypatch.setattr(paris, "fetch", block)


@pytest.fixture()
def data(tmp_path, monkeypatch):
    # Exact integer planes, so the straight midpoint is exact as well.
    y, x = np.mgrid[0:60, 0:107]
    flat = np.stack((x + 100, 3 * y + 11, 5 * x + 2 * y), axis=-1).astype("f4")
    expected = flat[4:54, 1:101][::-1, ::-1].copy()
    damaged = expected.copy()
    damaged[5:45, [9, 23, 65]] = -1
    raw = np.full((200, 400, 3), -1, dtype="f4")
    i, j = np.where(expand_mask(valid(damaged)))
    raw[i, j] = sample4(damaged, i, j)
    full = expand_mask(valid(expected))
    # The fixture contains no natural boundary losses or other holes.
    low = {
        "restored": 120,
        "columns": [9, 23, 65],
        "verified_vertices": 4880,
        "positions_left_outside_rule": 0,
        "retained_unchanged": True,
        "holdout": {
            "tested_columns": 3,
            "recovered": 150,
            "hidden": 150,
            "source_copy_error": {"p95": 0.0},
            "linear_midpoint_error": {"p95": 0.0},
        },
        "hires": {
            "verified_vertices": len(i),
            "restored": int(full.sum()) - len(i),
            "after": int(full.sum()),
            "mask_mismatches": 0,
            "retained_unchanged": True,
        },
    }
    cache = tmp_path / "cached"
    refs = {}
    for prefix, mesh in [
        (paris.PARIS + paris.NORM, damaged),
        (paris.PARIS + paris.FLAT, flat),
        (paris.HIGH, raw),
    ]:
        (cache / prefix).mkdir(parents=True)
        for k, axis in enumerate("xyz"):
            key = prefix + axis + ".tif"
            tifffile.imwrite(cache / key, mesh[..., k])
            refs[key] = paris.digest(cache / key)
    (tmp_path / "checksums.json").write_text(json.dumps(refs))
    (tmp_path / "audit.json").write_text(json.dumps({"PHercParis4": low}))
    monkeypatch.setattr(paris, "RESULTS", tmp_path)
    return cache, expected, refs


@pytest.mark.parametrize("native", [False, True])
def test_example(data, tmp_path, native):
    cache, original, keys = data
    out = tmp_path / "result"
    result = paris.run(cache, offline=True, native4=native, out=out)
    assert result == json.loads((out / "audit.json").read_text())
    assert len(result["input_sha256"]) == (9 if native else 6)
    assert all(paris.digest(cache / key) == sha for key, sha in keys.items())
    np.testing.assert_array_equal(original, load_grid(out / "normalized"))
    for name, prefix in [("normalized", paris.PARIS + paris.NORM)] + (
        [("native-4x", paris.HIGH)] if native else []
    ):
        before, after = load_grid(cache / prefix), load_grid(out / name)
        edit = tifffile.imread(out / name / "edited.tif")
        np.testing.assert_array_equal(edit, valid(after) & ~valid(before))
        np.testing.assert_array_equal(
            before[edit == 0].view("u4"), after[edit == 0].view("u4")
        )
    with pytest.raises(FileExistsError):
        paris.run(cache, offline=True, out=out)


def test_offline_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Offline"):
        paris.run(tmp_path / "cache", offline=True)
    assert list(tmp_path.iterdir()) == []


def test_no_overwrite(data, tmp_path):
    cache, _, refs = data
    key = next(iter(refs))
    p = cache / key
    p.write_bytes(b"incomplete cache")
    with pytest.raises(Mismatch, match="Cache SHA"):
        paris.run(cache, out=tmp_path / "result")
    assert not (tmp_path / "result").exists() and p.read_bytes() == b"incomplete cache"


@pytest.mark.parametrize("broken", [False, True])
def test_staging(tmp_path, monkeypatch, broken):
    expected = hashlib.sha256(b"good").hexdigest()

    def download(dir_, key):
        t = dir_ / key
        t.parent.mkdir(parents=True)
        t.write_bytes(b"bad" if broken else b"good")
        return t

    monkeypatch.setattr(paris, "fetch", download)
    key = "path/x.tif"
    if broken:
        with pytest.raises(Mismatch, match="Download SHA"):
            paris._plane(tmp_path, key, expected, False)
        assert not (tmp_path / key).exists()
    else:
        paris._plane(tmp_path, key, expected, False)
        assert (tmp_path / key).read_bytes() == b"good"
    assert not any(p.is_dir() for p in (tmp_path / "path").iterdir())


def test_unexpected_error_summary(data, tmp_path):
    cache, _, _ = data
    path = tmp_path / "audit.json"
    ref = json.loads(path.read_text())
    ref["PHercParis4"]["holdout"]["source_copy_error"]["p95"] = 1
    path.write_text(json.dumps(ref))
    with pytest.raises(Mismatch, match="source_copy_error"):
        paris.run(cache, offline=True, out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_offline_requires_cache(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["example", "--offline"])
    with pytest.raises(SystemExit) as exc:
        paris.main()
    assert exc.value.code == 2


def test_reject_output_in_cache(tmp_path):
    with pytest.raises(ValueError, match="non-nested"):
        paris.run(tmp_path, out=tmp_path / "output")


def test_cli_read_only(data, tmp_path, monkeypatch, capsys):
    cache, _, _ = data
    files = set(tmp_path.rglob("*"))
    monkeypatch.setattr(sys, "argv", ["example", "--cache", str(cache), "--offline"])
    paris.main()
    assert set(tmp_path.rglob("*")) == files
    assert "150/150 recovered" in capsys.readouterr().out


def test_mask_failure_has_no_completion_marker(data, tmp_path, monkeypatch):
    cache, _, _ = data
    out = tmp_path / "result"
    original = paris.save_copy

    def tamper(directory, coordinates, edited):
        original(directory, coordinates, edited)
        tifffile.imwrite(directory / "edited.tif", np.zeros(edited.shape, dtype="u1"))

    monkeypatch.setattr(paris, "save_copy", tamper)
    with pytest.raises(Mismatch, match="mask"):
        paris.run(cache, offline=True, out=out)
    assert not (out / "audit.json").exists()


def test_incomplete_write_has_no_completion_marker(data, tmp_path, monkeypatch):
    cache, _, _ = data
    out = tmp_path / "interrupted"

    def interrupt(fd):
        raise OSError("Interrupted write")

    monkeypatch.setattr(paris.os, "fsync", interrupt)
    with pytest.raises(OSError, match="Interrupted"):
        paris.run(cache, offline=True, out=out)
    assert list(out.glob("*")) == [out / "normalized"]


def test_existing_racing_download(tmp_path, monkeypatch):
    expected = hashlib.sha256(b"good").hexdigest()

    def download(stage, key):
        target = tmp_path / key
        target.write_bytes(b"foreign file")
        staged = stage / key
        staged.write_bytes(b"good")
        return staged

    monkeypatch.setattr(paris, "fetch", download)
    with pytest.raises(Mismatch, match="Cache SHA"):
        paris._plane(tmp_path, "test.tif", expected, False)
    assert (tmp_path / "test.tif").read_bytes() == b"foreign file"
