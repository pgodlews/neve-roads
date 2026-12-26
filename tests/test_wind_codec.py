import json
from types import SimpleNamespace

import numpy as np
import pytest

from neve_roads import wind_codec
from neve_roads.road_wind import RoadShelter, fingerprint
from neve_roads.shelter import Shelter


@pytest.fixture
def road():
    n = 900
    graph = SimpleNamespace(
        src=np.arange(n),
        dst=np.arange(n) + 1,
        flags=np.zeros(n, "u1"),
        coords=np.arange(2 * (n + 1)).reshape(-1, 2),
    )
    t = np.arange(16) * np.pi / 8
    phase = np.arange(600)[:, None] * 0.1
    rows = np.rint(90 + 40 * np.sin(t + phase) + 15 * np.cos(2 * t - phase)).astype(
        "u1"
    )
    rows[0, 0] = 255
    rows[2, :] = 255
    rows[3, 1] = 0
    rows[4, 2] = 200
    return RoadShelter(
        graph, Shelter(np.arange(600, dtype="i8") * 3 // 2, rows), {"sample": "test"}
    )


@pytest.mark.parametrize("profile", wind_codec.PROFILES)
def test_all_profiles(tmp_path, road, profile):
    path = tmp_path / "index.nrw"
    road.save(path, profile=profile)
    decoded = RoadShelter.load(road.graph, path)
    assert decoded.profile == profile
    assert decoded.metadata == road.metadata
    np.testing.assert_array_equal(decoded.index.keys, road.index.keys)
    original, approx = road.index.table, decoded.index.table
    np.testing.assert_array_equal(original == 255, approx == 255)
    np.testing.assert_array_equal(original[[0, 2, 3, 4]], approx[[0, 2, 3, 4]])
    if profile == "lossless":
        np.testing.assert_array_equal(original, approx)
    else:
        assert np.mean(np.abs(original.astype(float) - approx)) < 3
    assert np.isnan(decoded.index.lookup(0, 0))
    assert np.isnan(decoded.index.lookup(2, 90))
    assert decoded.index.lookup(1, 360) == decoded.index.lookup(1, 0)


def test_default_and_corruption(tmp_path, road):
    path = tmp_path / "wind"
    road.save(path)
    assert RoadShelter.load(road.graph, path).profile == "balanced"
    original = path.read_bytes()
    for data in (
        original[:-1],
        original + b"bad",
        original[:-1] + bytes([original[-1] ^ 127]),
        b"NRW3",
    ):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            RoadShelter.load(road.graph, path)
    with pytest.raises(ValueError, match="Unknown"):
        road.save(path, profile="none")


def test_legacy_and_repack(tmp_path, road, monkeypatch):
    from contextlib import nullcontext

    from neve_roads import cli

    src, dest = tmp_path / "old.npz", tmp_path / "wind.nrw"
    np.savez_compressed(
        src,
        version=1,
        graph=fingerprint(road.graph),
        spans=road.index.keys,
        table=road.index.table,
        metadata=json.dumps(road.metadata),
    )
    prior = RoadShelter.load(road.graph, src)
    np.testing.assert_array_equal(prior.index.table, road.index.table)
    monkeypatch.setattr(cli, "Graph", lambda path: nullcontext(road.graph))
    monkeypatch.setattr(
        "sys.argv", ["neve-roads", "compress-wind", "graph", str(src), str(dest)]
    )
    cli.main()
    assert RoadShelter.load(road.graph, dest).profile == "balanced"
    monkeypatch.setattr(
        "sys.argv", ["neve-roads", "compress-wind", "graph", str(dest), str(src)]
    )
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize("profile", wind_codec.PROFILES)
def test_all_missing(tmp_path, road, profile):
    road.index.table[:] = 255
    path = tmp_path / "wind"
    road.save(path, profile=profile)
    assert np.all(RoadShelter.load(road.graph, path).index.table == 255)


def test_large_stream_and_chunks(tmp_path):
    n = 65537
    keys = np.arange(n, dtype="i8")
    data = np.random.default_rng(42).integers(30, 151, (n, 16), dtype="u1")
    data[::17, 6] = 255
    path = tmp_path / "wind"
    wind_codec.write(path, Shelter(keys, data), "lossless", "id", {})
    got, _, _ = wind_codec.read(path, "id", n)
    np.testing.assert_array_equal(got.table, data)
    with pytest.raises(ValueError):
        wind_codec.read(path, "id", n - 1)


def test_interrupted_save_preserves_previous_index(tmp_path, road, monkeypatch):
    path = tmp_path / "wind.nrw"
    road.save(path, profile="lossless")
    old = path.read_bytes()

    def interrupted(*args):
        raise OSError("no space")

    monkeypatch.setattr(wind_codec, "_encode", interrupted)
    with pytest.raises(OSError):
        road.save(path)
    assert path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [path]


def test_bounded_profile_exception_after_block_boundary(tmp_path):
    n = 65539
    keys = np.arange(n, dtype="i8")
    data = np.full((n, 16), 120, dtype="u1")
    data[-1, 8] = 255
    path = tmp_path / "index"
    wind_codec.write(path, Shelter(keys, data), "balanced", "id", {})
    got, _, _ = wind_codec.read(path, "id", n)
    np.testing.assert_array_equal(got.table, data)
