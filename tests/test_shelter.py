import numpy as np
import pytest

from neve_roads import shelter
from neve_roads.shelter import RADII, SECTORS, Shelter, exposure
from neve_roads.source import BRIDGE, COVERED, TUNNEL
from neve_roads.wind import Wind, drag_term, samples


def test_horizon_and_permeability():
    ground = np.array([100.0])
    dtm = np.full((1, SECTORS, len(RADII)), 100.0)
    dsm = dtm.copy()
    dsm[0, 0, 1] += 10
    solid = exposure(ground, dtm, dsm, np.zeros_like(dsm))
    trees = exposure(ground, dtm, dsm, dsm - dtm)
    assert solid[0, 0] < trees[0, 0] < 0.75
    assert solid[0, 0] < solid[0, 1] < solid[0, 2]
    assert solid[0, -1] == solid[0, 1]
    assert solid[0, 8] == pytest.approx(0.75)
    dsm[0, 0, :3] = np.nan
    assert np.isnan(exposure(ground, dtm, dsm, np.zeros_like(dsm))[0, 0])
    assert np.isfinite(exposure(ground, dtm, dsm, np.zeros_like(dsm))[0, 1])
    assert np.isnan(exposure(ground * np.nan, dtm, dsm, np.zeros_like(dsm))).all()


def test_index_roundtrip_and_wrap(tmp_path):
    a = np.full((1, 16), 120, "u1")
    a[0, 0] = 40
    a[0, 1] = 255
    s = Shelter(np.array([101], "i8"), a)
    path = tmp_path / "test.npz"
    s.save(path)
    s = Shelter.load(path)
    np.testing.assert_allclose(
        s.lookup(101, [0, 360, -11.25, 348.75, 180]), [0.2, 0.2, 0.4, 0.4, 0.6]
    )
    assert np.isnan(s.lookup([100, 102, 101], [0, 0, 22.5])).all()
    assert np.isnan(s.lookup(101, 0, average=True))
    with pytest.raises(ValueError):
        Shelter(np.array([1, 1]), np.zeros((2, 16), "u1"))


def test_compass_and_grid_rotation(monkeypatch):
    class Grid:
        @staticmethod
        def transform(lon, lat):
            return 500 + lat, 1000 + lat

    monkeypatch.setattr(shelter, "_projection", lambda: Grid())
    rows = np.full((1, 16), 100, "u1")
    rows[0, 2], rows[0, 10] = 60, 140
    s = Shelter(np.array([500001000]), rows)
    # A southward air vector comes from true north, grid bearing 45° here.
    np.testing.assert_allclose(
        s.factors(np.zeros(2), np.zeros(2), np.zeros(2), np.array([-5.0, 5.0])),
        [0.3, 0.7],
    )


def test_shelter_build_bng_rays(monkeypatch):
    class Packs:
        def __init__(self, root):
            pass

        def read(self, x, y):
            z = np.zeros((3, *x.shape), "f4")
            z[1, y >= 10001] = 15
            return z

    monkeypatch.setattr(shelter, "_Packs", Packs)
    # A wall on the next tile to the north must shelter the southern site.
    s = shelter.build_cells(None, [9999, 9999, 9998], workers=2)
    assert len(s.keys) == 2
    assert s.lookup(9999, 0) < s.lookup(9999, 180)
    assert s.lookup(9999, 0) < s.lookup(9999, 0, average=True)


def test_tunnel_bridge_and_fallback():
    class Cache:
        def factors(self, *args, **kwargs):
            return np.array([0.2, 0.2, 0.2, 0.2, np.nan])

    flags = np.array([0, TUNNEL, COVERED, BRIDGE, 0])
    zero = np.zeros(5)
    wind = Wind((-10, 0), Cache())
    h, c, valid = wind.components(zero, zero, zero, np.ones(5), zero, flags)
    np.testing.assert_allclose(h, [2, 0, 0, 6, 6])
    assert not c.any()
    assert valid.tolist() == [True, False, False, False, False]
    with pytest.raises(ValueError):
        Wind((np.nan, 1)).components(zero, zero, zero, zero, zero, flags)
    assert drag_term(20, 5, 0) == 625
    assert drag_term(20, 0, 5) > 400
    assert drag_term(5, -10, 0) == -25


def test_sample_bends_and_zero_spans():
    route = {"geometry": {"coordinates": [[0, 0], [1, 0], [1, 0], [1, 1]]}}
    lon, lat, x, y = samples(route, np.array([5, 0, 5]), np.array([2.5, 7.5]))
    np.testing.assert_allclose([lon, lat, x, y], [[0.5, 1], [0, 0.5], [1, 0], [0, 1]])


def test_osm_building_heights_and_no_double_counting():
    from neve_roads.buildings import height

    assert height({"height": "9 m", "building:levels": "4"}) == (9, "height")
    assert height({"height": "10ft"})[0] == pytest.approx(3.048)
    assert height({"height": "unknown", "building:levels": "4"}) == (12, "levels")
    assert np.isnan(height({})[0])
    ground = np.zeros(1)
    dtm = np.zeros((1, SECTORS, len(RADII)))
    building = dtm.copy()
    building[:, 0] = 12
    expected = exposure(ground, dtm, building, dtm)
    for surface in (building, dtm):
        np.testing.assert_allclose(
            exposure(ground, dtm, surface, dtm, buildings=building), expected
        )


def test_courtyard_and_overlap():
    pytest.importorskip("rasterio")
    sh = pytest.importorskip("shapely")
    from neve_roads.buildings import Buildings

    outer = sh.box(980, 980, 1020, 1020)
    courtyard = sh.box(990, 990, 1010, 1010)
    complex_ = sh.difference(outer, courtyard)
    b = Buildings.rasterize(
        np.array([sh.box(980, 980, 985, 985), complex_]), np.array([12, 8]), {}
    )
    np.testing.assert_allclose(
        b.sample(np.array([981, 989, 1000, 1018]), np.array([981, 989, 1000, 1018])),
        [12, 8, 0, 8],
    )
