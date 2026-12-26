import numpy as np
import pytest

from neve_roads import Graph
from neve_roads.energy import estimate, rank
from neve_roads.routing import Router, Snap, Vehicle
from neve_roads.timing import Timings, duration_at


class Heights:
    def __init__(self, data):
        self.data = data

    def read(self, a, b):
        return self.data[a:b]


@pytest.fixture
def fork():
    # 0 -> 1 -> 2 (hill) -> 4 -> 5
    #         -> 3 (level) /
    g = Graph.__new__(Graph)
    g.src = np.array([0, 1, 2, 1, 3, 4], "u4")
    g.dst = np.array([1, 2, 4, 3, 4, 5], "u4")
    g.coords = np.array(
        [[-900, 0], [0, 0], [900, 0], [900, 400], [1800, 0], [2700, 0]], "i4"
    )
    g.ids = np.arange(10, 16, dtype="u8")
    g.length = np.array([100, 100, 100, 110, 110, 100], "f4")
    g.geometry = np.arange(6, dtype="u4")
    g.geometry_offsets = np.arange(7, dtype="u4")
    g.flags = np.zeros(6, "u1")
    g.directions = np.ones(6, "u1")
    g.directions[-1] = 3
    g.state_geometry = np.r_[g.geometry + np.uint32(1 << 31), np.uint32(5)]
    g.state_ids = np.arange(7)
    g.turn_offsets = np.array([0, 2, 3, 4, 5, 6, 6, 6], "u4")
    g.successors = np.array([1, 3, 2, 5, 4, 5], "u4")
    g.offsets = 2 * np.arange(7)
    g.profiles = Heights(np.array([0, 0, 0, 11, 11, 0, 0, 0, 0, 0, 0, 0], float))
    from neve_roads.topology import keys

    k = keys(g.src, g.dst)
    g.order = np.argsort(k)
    g.key = k[g.order]
    t = Timings(np.tile(g.length / 10, (2, 1)), np.zeros((2, 6)), np.zeros(6))
    return g, t


def test_search_and_rerank(fork):
    g, t = fork
    start = Snap.from_pair(g, 10, 11, [-0.00045, 0])
    end = Snap(5, 0.5)
    router = Router(g, t)
    paths = [(0, 3, 4, 5), (0, 1, 2, 5)]
    assert list(router.paths(start, end)) == paths
    assert list(router.paths(start, end)) == paths
    assert list(Router(g, t, terrain=False).paths(start, end)) == paths[1:]
    candidates = list(router.candidates(start, end))
    assert [r["duration"] for r in candidates] == [32, 30]
    assert candidates[0]["legs"][0]["annotation"]["nodes"] == [10, 11, 13, 14, 15]
    ranked = list(rank(g, candidates))
    assert len(ranked) == 2
    assert ranked[0][1].ascent_m == 0
    assert ranked[1][1].ascent_m > 9
    assert ranked[0][0] < ranked[1][0]
    assert list(rank(g, candidates, max_seconds=31)) == ranked[1:]
    assert list(rank(g, candidates, max_seconds=29)) == []


def test_turn_exclusion_and_time(fork):
    g, t = fork
    t.turns[1] = np.inf
    t.turns[0] = 3.2
    (route,) = Router(g, t).candidates(Snap(0, 0), Snap(5, 1))
    assert route["duration"] == 43.2
    assert estimate(g, route).ascent_m > 9
    t.turns[0] = np.inf
    assert not list(Router(g, t).paths(Snap(0, 0), Snap(5, 1)))


def test_same_span_and_reverse(fork):
    g, t = fork
    r = Router(g, t)
    assert not list(r.candidates(Snap(0, 0.75), Snap(0, 0.25)))
    (route,) = r.candidates(Snap(5, 0.75), Snap(5, 0.25))
    assert route["duration"] == 5
    assert route["legs"][0]["annotation"]["nodes"] == [15, 14]
    assert estimate(g, route).distance_m == pytest.approx(50, abs=0.2)
    with pytest.raises(ValueError):
        list(r.paths(Snap(-1, 0), Snap(5, 1)))
    with pytest.raises(ValueError):
        list(r.paths(Snap(1, 0), Snap(5, 1), penalties=[-1]))


def test_duplicate_state_does_not_create_turn(fork):
    g, t = fork
    # Only the history-dependent copy of state 1 leads to state 2.
    g.state_geometry[6] = g.state_geometry[1]
    g.turn_offsets = np.array([0, 2, 2, 3, 4, 5, 5, 6], "u4")
    g.successors = np.array([6, 3, 5, 4, 5, 2], "u4")
    r = Router(g, t)
    assert not list(r.paths(Snap(1, 0.5), Snap(2, 0.5)))
    assert list(r.paths(Snap(0, 0.5), Snap(1, 0.5))) == [(0, 6)]
    assert list(r.paths(Snap(0, 0.5), Snap(2, 0.5))) == [(0, 6, 2)]


def test_nonnegative_proxy_and_validation(fork):
    g, t = fork
    for rise in (-30, -1, 0, 20):
        assert Vehicle().cost(100, rise, 10) > 0
    with pytest.raises(ValueError):
        Vehicle(efficiency=0)
    t.turns[0] = -1
    with pytest.raises(ValueError):
        Router(g, t)


def test_packed_duration_word_boundaries():
    values = [0, 1, 4194303, 600, 300, 10, 1234, 100]
    packed = sum(v << (22 * i) for i, v in enumerate(values)).to_bytes(24, "little")
    assert (
        duration_at(np.frombuffer(packed, "<u8"), np.arange(len(values))).tolist()
        == values
    )


def test_timing_adapter(monkeypatch, tmp_path):
    import hashlib
    from types import SimpleNamespace

    from neve_roads import timing

    # A two-span geometry with an interior 2 s delay and a second
    # geometry reached via a 3 s turn. Durations are deciseconds.
    fwd = [4194303, 40, 20, 50, 4194303, 30]
    packed = sum(v << (22 * i) for i, v in enumerate(fwd)).to_bytes(24, "little")
    arrays = {
        "segment_data/index": [0, 4, 6],
        "segment_data/nodes": [0, 1, 1, 2, 2, 3],
        "segment_data/forward_durations/packed": np.frombuffer(packed, "<u8"),
        "segment_data/reverse_durations/packed": np.frombuffer(packed, "<u8"),
        "edge_based_edge_list": [[0, 1, 0, 0, 0, 140]],
        "ebg_node_data/nodes": [[0, 0, 0], [0, 0, 0]],
        "turn_penalty/weight": [32767],
        "turn_penalty/duration": [30],
    }

    def get(base, suffix, name, *args, **kwargs):
        return np.asarray(arrays[name])

    monkeypatch.setattr(timing, "member", get)
    hashes = {}
    for ext in ["geometry", "ebg", "ebg_nodes"]:
        (tmp_path / ("test." + ext)).write_bytes(b"fixture")
        hashes[ext] = hashlib.sha256(b"fixture").hexdigest()
    g = SimpleNamespace(
        metadata={"osrm_sha256": hashes},
        geometry=np.array([0, 0, 1]),
        geometry_offsets=np.array([0, 2, 3]),
        state_ids=np.arange(2),
        state_geometry=np.array([1 << 31, (1 << 31) + 1]),
        turn_offsets=np.array([0, 1, 1]),
        successors=np.array([1]),
    )
    t = Timings.from_osrm(g, tmp_path / "test")
    assert t.seconds[0].tolist() == [4, 5, 3]
    assert t.delay[0].tolist() == [2, 0, 0]
    assert np.isinf(t.turns[0])
    arrays["turn_penalty/duration"] = [29]
    with pytest.raises(ValueError, match="disagree"):
        Timings.from_osrm(g, tmp_path / "test")
    hashes["geometry"] = "invalid"
    with pytest.raises(ValueError, match="mismatch"):
        Timings.from_osrm(g, tmp_path / "test")


def test_optional_route_wind(fork):
    from neve_roads.wind import Wind

    g, t = fork
    (route,) = Router(g, t).candidates(Snap(5, 0), Snap(5, 1))
    base = estimate(g, route)
    assert base.shelter_coverage is None

    def tail(elapsed, lon, lat):
        assert np.all(np.diff(elapsed) > 0)
        assert 0 < elapsed[0] < elapsed[-1] < route["duration"]
        return 5, 0

    assert estimate(g, route, wind=Wind((0, 0))).kwh == pytest.approx(base.kwh)
    assert estimate(g, route, wind=Wind(tail)).kwh < base.kwh
    kwh, e, _ = next(rank(g, [route], wind=Wind((-5, 0))))
    assert kwh > base.kwh
    assert e.shelter_coverage == 0


def test_wind_can_change_search_and_keep_calm_routes(fork, tmp_path):
    from neve_roads.road_wind import RoadShelter
    from neve_roads.shelter import Shelter
    from neve_roads.wind import Wind

    g, t = fork
    g.profiles.data[:] = 0
    table = np.full((6, 16), 150, "u1")
    table[3:5, 4] = 30
    shelter = RoadShelter(g, Shelter(np.arange(6), table), {})
    path = tmp_path / "road.npz"
    shelter.save(path)
    shelter = RoadShelter.load(g, path)
    a, b = Snap(0, 0), Snap(5, 1)
    head = Wind.from_bearing(16, 90, shelter=shelter)
    tail = Wind.from_bearing(16, 270, shelter=shelter)
    routes = Router(g, t, wind=head)
    assert list(routes.paths(a, b, penalties=[0], include_calm=True)) == [
        (0, 3, 4, 5),
        (0, 1, 2, 5),
    ]
    assert list(Router(g, t, wind=tail).paths(a, b, penalties=[0])) == [(0, 1, 2, 5)]
    assert np.all(Router(g, t, wind=tail).wh >= 0)
    assert all(
        r[1].shelter_coverage == pytest.approx(1)
        for r in rank(g, routes.candidates(a, b), wind=head)
    )
    g.coords[0, 0] += 1
    with pytest.raises(ValueError, match="mismatch"):
        RoadShelter.load(g, path)


def test_speed_and_search_heading(fork):
    from neve_roads.wind import Wind

    g, t = fork
    g.profiles.data[:] = 0
    calm = Router(g, t)
    west = Router(g, t, wind=Wind.from_bearing(16, 270))
    assert west.wh[5] < calm.wh[5]
    assert west.wh[6] > calm.wh[6]
    v = Vehicle()

    def headwind_extra(speed):
        return v.cost(1000, 0, 1000 / speed, (10, 0)) - v.cost(1000, 0, 1000 / speed)

    assert headwind_extra(30) > headwind_extra(10) > 0
    with pytest.raises(ValueError):
        Wind.from_bearing(-1, 270)
    with pytest.raises(TypeError):
        Router(g, t, wind=Wind(lambda *_: (0, 1)))
