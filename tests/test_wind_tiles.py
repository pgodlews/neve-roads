import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from neve_roads import wind_tiles as wt
from neve_roads.road_wind import fingerprint
from neve_roads.shelter import Shelter


def test_chunks_across_boundary(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(wt, "SIZE", 500)
    base = np.array([229, 499, 100])
    y = np.array([489, 499, 10])

    def open_pack(path):
        a, b = map(int, path.split(","))
        grid = SimpleNamespace(bounds=(a, b, a + 500, b + 500))

        class Pack:
            geo, shape, chunks = grid, (500, 500), (128, 128)

            def read(self, slices, threads):
                r, c = slices
                return (
                    a
                    + np.arange(c.start, c.stop)
                    + 1000 * (b + 499 - np.arange(r.start, r.stop)[:, None])
                )

        return nullcontext(Pack())

    monkeypatch.setitem(sys.modules, "neve", SimpleNamespace(open_pack=open_pack))
    packs = SimpleNamespace(
        tiles={("dtm", a, b): f"{a},{b}" for a in (0, 500) for b in (0, 500)}
    )
    z = wt._read(packs, 0, 0, base, y, 110)
    assert np.isnan(z[1:]).all()
    for i, j in zip(base, y):
        for dx in [-110, -5, 0, 110]:
            for dy in [-110, -5, 0, 110]:
                x1, y1 = i + dx, j + dy
                v = z[0, 749 - y1, x1 + 250]
                if min(x1, y1) < 0:
                    assert np.isnan(v)
                else:
                    assert v == x1 + 1000 * y1


def test_tile_merge_rotation_missing_and_duplicates(tmp_path):
    g = SimpleNamespace(
        src=np.arange(2),
        dst=np.arange(2) + 1,
        coords=np.zeros((3, 2)),
        flags=np.zeros(2),
    )
    sites = tmp_path / "sites"
    sites.mkdir()
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    rows = np.arange(64, dtype="u1").reshape(4, 16) + 42
    rows[0, 0] = rows[1, 7] = rows[2, 7] = 255
    angles = np.array([0.0, -2.0, 1.0, 3.0])
    counts = np.array([3, 1])
    for name, value in [
        ("order", [0, 2, 1, 3]),
        ("spans", np.arange(2, dtype="i8")),
        ("angle", angles),
        ("count", counts),
    ]:
        np.save(sites / f"{name}.npy", value)
    for k, idx in [(1, [0, 2]), (2, [1, 3])]:
        np.save(sites / f"{k}.npy", idx)
        np.savez(tiles / f"{k}.npz", table=rows[idx], cells=2)
    (sites / "complete").write_text(
        json.dumps({"tiles": 2, "spans": 2, "samples": 4, "graph": fingerprint(g)})
    )
    merged = wt.assemble(g, tmp_path, osm=False)
    ref = Shelter(np.arange(4, dtype="i8"), rows)
    for j in range(16):
        vals = ref.lookup(ref.keys, angles + j * 22.5)
        first = (
            np.rint(200 * np.nanmean(vals[:3]))
            if np.isfinite(vals[:3]).sum() >= 2
            else 255
        )
        np.testing.assert_array_equal(
            merged.index.table[:, j], [first, round(200 * vals[3])]
        )
    (tiles / "2.npz").unlink()
    with pytest.raises(FileNotFoundError):
        wt.assemble(g, tmp_path, osm=False)


def test_resume_and_changed_inputs(monkeypatch, tmp_path):
    from neve_roads import shelter

    g = SimpleNamespace(
        src=np.arange(1),
        dst=np.arange(1) + 1,
        coords=np.zeros((2, 2)),
        flags=np.zeros(1),
    )
    monkeypatch.setattr(shelter, "_Packs", lambda root: SimpleNamespace(tiles={}))
    monkeypatch.setattr(
        shelter, "_projection", lambda: SimpleNamespace(description="test")
    )

    def prepare(graph, folder, spacing):
        folder.mkdir()
        (folder / "complete").write_text(
            json.dumps({"tiles": 1, "spans": 1, "samples": 1, "graph": fingerprint(g)})
        )
        for name, values in [
            ("spans", [0]),
            ("angle", [0.0]),
            ("order", [0]),
            ("count", [1]),
            ("1", [24]),
        ]:
            np.save(folder / f"{name}.npy", np.array(values))

    monkeypatch.setattr(wt, "partition_roads", prepare)

    def run(*args):
        return np.full((1, 16), 120, dtype="u1"), 1

    monkeypatch.setattr(wt, "compute_tile", run)
    # Use a synchronous executor to run the stub without optional geospatial dependencies.
    import concurrent.futures

    class Inline(concurrent.futures.Executor):
        def __init__(self, max_workers, initializer, initargs):
            initializer(*initargs)

        def submit(self, fn, *args):
            f = concurrent.futures.Future()
            f.set_result(fn(*args))
            return f

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Inline)
    prior = wt.build_country(g, None, tmp_path)
    monkeypatch.setattr(
        wt, "compute_tile", lambda *a: pytest.fail("recomputed a finished square")
    )
    resumed = wt.build_country(g, None, tmp_path)
    np.testing.assert_array_equal(prior.index.table, resumed.index.table)
    with pytest.raises(ValueError, match="inputs changed"):
        wt.build_country(g, None, tmp_path, radius=80)
