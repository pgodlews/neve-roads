import json

import numpy as np
import pytest

from neve_roads import Graph, Profile
from neve_roads.codec import BLOCK, Profiles, encode
from neve_roads.source import BRIDGE, FERRY, GAP, TUNNEL, flag
from neve_roads.topology import keys, tags_for_edges, unpack


@pytest.fixture
def graph(tmp_path):
    a = np.array([0, 1, 2], dtype="u4")
    b = a + 1
    arrays = {
        "ids": np.array([10, 20, 30, 40], dtype="u8"),
        "coords": np.array([[0, 0], [90, 0], [180, 0], [270, 0]], dtype="i4"),
        "src": a,
        "dst": b,
        "directions": [3, 1, 3],
        "order": a,
        "key": keys(a, b),
        "length": [10.0, 10.0, 10.0],
        "flags": [0, BRIDGE, 0],
        "geometry": [0, 1, 2],
        "geometry_offsets": [0, 1, 2, 3],
        "state_ids": [0, 1, 2, 3],
        "state_geometry": [1 << 31, 0, (1 << 31) | 1, (1 << 31) | 2],
        "turn_offsets": [0, 1, 1, 2, 2],
        "successors": [2, 3],
        "offsets": [0, 3, 6, 9],
    }
    for name, value in arrays.items():
        np.save(tmp_path / f"{name}.npy", np.asarray(value))
    encode(tmp_path, np.array([0.0, 1.0, 2.0, 2.0, -50.0, 4.0, 4.0, 5.0, 6.0]))
    (tmp_path / "manifest.json").write_text(json.dumps({"format": 1, "codec": "delta"}))
    with Graph(tmp_path) as g:
        yield g


def test_reversal_and_one_way(graph):
    np.testing.assert_allclose(graph.edge(20, 10).elevation_m, [2, 1, 0])
    with pytest.raises(KeyError):
        graph.edge(30, 20)
    with pytest.raises(KeyError):
        graph.edge(10, 99)
    assert list(graph.state_spans(1)) == [(20, 10)]
    assert graph.turns(0).tolist() == [2]
    assert graph.turns(1).size == 0


def route(nodes, dist, x):
    return {
        "geometry": {"coordinates": [[i * 1e-6, 0] for i in x]},
        "legs": [{"annotation": {"nodes": nodes, "distance": dist}}],
    }


def test_snapped_endpoints(graph):
    p = graph.route(route([10, 20], [5], [22.5, 67.5]))
    np.testing.assert_allclose(p.elevation_m, [0.5, 1, 1.5])
    np.testing.assert_allclose(p.distance_m, [0, 2.5, 5])
    p = graph.route(route([20, 10], [5], [67.5, 22.5]))
    np.testing.assert_allclose(p.elevation_m, [1.5, 1, 0.5])


def test_structure_is_a_gap(graph):
    p = graph.route(route([10, 20, 30, 40], [10] * 3, [0, 90, 180, 270]))
    assert p.summary()["unknown_m"] == 10
    assert p.summary()["ascent_m"] == 4
    assert p.energy(speed_kmh=50)["modelled_m"] == 20
    assert np.isnan(p.elevation_m[3])


def test_outside_and_missing_are_not_bridged(graph):
    p = graph.route(route([101, 102], [40], [900, 1200]))
    assert p.summary()["coverage"] == 0
    p = graph.route(route([10, 20, 40, 30], [10, 20, 10], [0, 90, 270, 180]))
    assert p.summary()["unknown_m"] == 20
    assert p.summary()["descent_m"] == 2
    with pytest.raises(ValueError):
        graph.route(route([10, 20, 30], [10, 10], [0, 180]))


def test_energy_sign_and_limits():
    uphill = Profile(np.array([0.0, 100]), np.array([0.0, 10.0]), np.array([0]))
    downhill = Profile(uphill.distance_m, uphill.elevation_m[::-1], uphill.flags)
    assert uphill.energy(speed_kmh=40)["terrain_delta_kwh"] > 0
    assert downhill.energy(speed_kmh=40)["terrain_delta_kwh"] < 0
    assert downhill.energy(speed_kmh=40, regen_kw=0, aux_kw=0)["battery_kwh"] == 0
    with pytest.raises(ValueError):
        uphill.energy(speed_kmh=0)


def test_codec_boundaries_and_nan(tmp_path):
    z = np.random.default_rng(42).uniform(-30, 1000, 2 * BLOCK + 37)
    z[BLOCK - 1 : BLOCK + 1] = np.nan
    encode(tmp_path, z)
    r = Profiles(tmp_path, "delta")
    for start, end in [
        (0, BLOCK),
        (BLOCK - 1, BLOCK + 1),
        (BLOCK, len(z)),
        (0, len(z)),
    ]:
        np.testing.assert_allclose(
            r.read(start, end), z[start:end], atol=0.020001, rtol=0
        )
    with pytest.raises(ValueError):
        encode(tmp_path, np.array([3000.0]))


def test_nvpk_roundtrip(tmp_path):
    pytest.importorskip("neve")
    z = np.linspace(-2, 10, 261, dtype="f4")
    z[40:50] = np.nan
    encode(tmp_path, z, "nvpk")
    r = Profiles(tmp_path, "nvpk")
    np.testing.assert_allclose(r.read(0, len(z)), z, atol=0.0201)
    r.close()


def test_tags_and_bitpacking():
    ids = [2**33 + 1, 2**33 + 100, 2**34 - 1]
    raw = sum(v << (34 * i) for i, v in enumerate(ids)).to_bytes(24, "little")
    assert unpack(np.frombuffer(raw, "<u8"), 3).tolist() == ids
    flags = tags_for_edges(
        np.asarray(ids, "u8"),
        np.array([1, 1], "u4"),
        np.array([0, 2], "u4"),
        np.asarray([[*ids[:2], BRIDGE], [*ids[:2], TUNNEL], [1, 2, GAP]], "u8"),
    )
    assert flags.tolist() == [BRIDGE | TUNNEL, 0]
    assert flag({"route": "ferry", "bridge": "no"}) == FERRY


def test_stale_geometry(graph):
    p = graph.route(route([10, 20, 30], [10, 10], [0, 180, 270]))
    assert p.summary()["coverage"] == 0
    assert p.energy(speed_kmh=60)["battery_kwh"] is None
    r = route([10, 20], [10], [0, 90])
    r["geometry"]["coordinates"][0][1] = 1.0
    assert graph.route(r).summary()["coverage"] == 0


def test_grades_are_directional(graph):
    x, grade = next(graph.edge(20, 10).grades(0))
    np.testing.assert_allclose(x, [2.5, 7.5])
    np.testing.assert_allclose(grade, [-20, -20])


@pytest.mark.parametrize("cm", [2, 5, 10, 20, 50])
def test_configurable_error(cm, tmp_path):
    z = np.random.default_rng(16).uniform(-20, 1030, BLOCK + 41)
    z[20] = np.nan
    encode(tmp_path, z, "delta", cm / 100)
    r = Profiles(tmp_path, "delta", cm / 100)
    np.testing.assert_allclose(z, r.read(0, len(z)), atol=cm / 100 + 1e-8, rtol=0)
