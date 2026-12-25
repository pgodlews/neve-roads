"""Reproducible, public-location OSRM benchmark. Requires the matching build workspace."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neve_roads import Graph
from neve_roads.codec import Profiles
from neve_roads.terrain import read

# City and countryside locations. Each bearing uses the same fixed angular offset.
CENTRES = [
    (-2.60, 51.46),
    (-0.13, 51.51),
    (-1.54, 53.79),
    (-2.24, 53.48),
    (-1.47, 53.38),
    (-2.89, 54.32),
    (-1.86, 53.26),
    (-2.36, 51.38),
    (0.12, 52.21),
    (-3.53, 50.72),
    (-1.61, 54.98),
    (-1.89, 52.48),
]


def fetch(url, folder):
    import requests

    folder.mkdir(exist_ok=True, parents=True)
    for i, (lon, lat) in enumerate(CENTRES):
        for j, (dx, dy) in enumerate(
            ((0.04, 0.02), (-0.08, 0.04), (0.16, -0.05), (-0.20, -0.11))
        ):
            dest = folder / f"{i:02}-{j}.json"
            if dest.exists():
                continue
            points = f"{lon},{lat};{lon + dx:.6f},{lat + dy:.6f}"
            response = requests.get(
                url.rstrip("/") + "/route/v1/driving/" + points,
                params={
                    "overview": "full",
                    "geometries": "geojson",
                    "annotations": "nodes,distance",
                    "alternatives": 3,
                },
                timeout=30,
            )
            response.raise_for_status()
            dest.write_text(json.dumps(response.json()["routes"]))
            time.sleep(0.15)


def sample(task):
    import neve

    path, index, x, y = task
    pack = neve.open_pack(str(path))
    try:
        return index, pack.geo.sample(x, y).values
    finally:
        pack.close()


class Reference:
    def __init__(self, index, values):
        self.index, self.values = index, values

    def read(self, a, b):
        i = np.searchsorted(self.index, a)
        if self.index[i] != a or self.index[i + b - a - 1] != b - 1:
            raise ValueError("Unexpected reference query")
        return self.values[i : i + b - a].copy()


def reference(g, work, standard, routes):
    import neve_rs

    spans = np.unique(
        np.concatenate(
            [
                g.locate(leg["annotation"]["nodes"])[0]
                for r in routes
                for leg in r["legs"]
            ]
        )
    )
    spans = spans[spans >= 0]
    start, stop = g.offsets[spans], g.offsets[spans + 1]
    count = (stop - start).astype("i8")
    index = np.repeat(start.astype("i8") - np.cumsum(count) + count, count) + np.arange(
        count.sum()
    )
    values = np.full(len(index), np.nan, dtype="f4")
    tile, cell = [read(work, k)[index] for k in ("tile", "cell")]
    packs = sorted(standard.glob("[A-Z][A-Z][0-9][0-9].nvpk"))
    x, y, _ = neve_rs.geo_bng_parse([p.stem for p in packs])
    lookup = dict(zip(((x // 10000) * 100 + y // 10000).astype(int), packs))
    tasks = []
    for k in np.unique(tile):
        if k not in lookup:
            continue
        i = np.flatnonzero(tile == k)
        rows, cols = np.divmod(cell[i], 10000)
        tasks.append(
            (
                lookup[k],
                i,
                int(k // 100) * 10000 + cols + 0.5,
                int(k % 100) * 10000 + 9999.5 - rows,
            )
        )
    print("Standard tiles", len(tasks), "unique samples", len(index), flush=True)
    with ProcessPoolExecutor(5) as pool:
        for i, z in pool.map(sample, tasks):
            values[i] = z
    return Reference(index, values)


def score(g, routes, reader):
    g.profiles = reader
    scores = []
    grades = []
    for r in routes:
        p = g.route(r)
        s = p.summary()
        e = p.energy(speed_kmh=50)
        # Compare routes using flat-road energy on uncovered spans equally for every codec.
        baseline = e["flat_kwh"] / e["modelled_m"] * s["distance_m"]
        scores.append(
            (
                s["distance_m"],
                e["modelled_m"],
                s["ascent_m"],
                e["terrain_delta_kwh"] * 1000,
                baseline + e["terrain_delta_kwh"],
            )
        )
        grades.append(np.concatenate([v for _, v in p.grades()]))
    return np.array(scores), np.concatenate(grades)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["graph", "work", "standard", "bench"]:
        p.add_argument(key, type=Path)
    p.add_argument("--osrm-url", required=True)
    args = p.parse_args()
    folder = args.bench / "routes"
    fetch(args.osrm_url, folder)
    with Graph(args.graph) as graph:
        groups = []
        for path in sorted(folder.glob("*.json")):
            group = [
                r
                for r in json.loads(path.read_text())
                if graph.route(r).summary()["coverage"] >= 0.90
            ]
            if group:
                groups.append(group)
        routes = [r for group in groups for r in group]
        print(
            "groups",
            len(groups),
            "multi",
            sum(len(g) > 1 for g in groups),
            "routes",
            len(routes),
            flush=True,
        )
        reference_reader = reference(graph, args.work, args.standard, routes)
        ref, slopes = score(graph, routes, reference_reader)
        print(
            "total km",
            ref[:, 0].sum() / 1000,
            "known km",
            ref[:, 1].sum() / 1000,
            flush=True,
        )

        def winners(rows):
            offset = 0
            for group in groups:
                if len(group) > 1:
                    yield int(np.argmin(rows[offset : offset + len(group), 4]))
                offset += len(group)

        best = list(winners(ref))
        print(
            "cm, P50/P95 abs gain m/km, P50/P95 abs Wh/km, grade RMSE pp, changed winners",
            flush=True,
        )
        raw = np.load(args.bench / "raw.npy", mmap_mode="r")
        for cm in [0, 2, 5, 10, 20, 50]:
            reader = (
                Profiles(args.bench / f"delta-{cm}", "delta", cm / 100)
                if cm
                else Reference(reference_reader.index, raw[reference_reader.index])
            )
            rows, slope = score(graph, routes, reader)
            np.testing.assert_allclose(rows[:, :2], ref[:, :2])
            errors = np.abs(rows[:, 2:4] - ref[:, 2:4]) / (ref[:, 1:2] / 1000)
            q = np.percentile(errors, [50, 95], axis=0).T.ravel()
            print(
                cm,
                *np.round(q, 4),
                round(np.sqrt(np.mean((slopes - slope) ** 2)), 4),
                sum(i != j for i, j in zip(winners(rows), best)),
                flush=True,
            )
