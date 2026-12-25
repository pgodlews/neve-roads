"""Plan regular horizontal samples and gather from 1 m British National Grid packs."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from .source import FERRY


def read(folder, name):
    return np.load(folder / f"{name}.npy", mmap_mode="r")


def plan(work, output, step=5.0):
    if not np.isfinite(step) or step < 1:
        raise ValueError("Specify a spacing of at least one metre")
    work, output = Path(work), Path(output)
    a, b, length, flags = (read(output, n) for n in ("src", "dst", "length", "flags"))
    xy = read(work, "xy")
    counts = np.maximum(1, np.ceil(length.astype(float) / step)).astype("u4") + 1
    counts[flags & FERRY != 0] = 2
    offsets = np.r_[0, np.cumsum(counts, dtype="i8")]
    n = int(offsets[-1])
    if n >= 2**32:
        raise ValueError("Too many samples for format v1")
    print("Planning", n, "samples", flush=True)
    np.save(output / "offsets.npy", offsets.astype("u4"))
    tile = open_memmap(work / "tile.npy", "w+", "u2", (n,))
    cell = open_memmap(work / "cell.npy", "w+", "u4", (n,))
    for start in range(0, len(a), 150000):
        stop = min(start + 150000, len(a))
        sl = slice(offsets[start], offsets[stop])
        idx = np.repeat(np.arange(start, stop), counts[start:stop])
        t = (np.arange(sl.start, sl.stop) - offsets[idx]) / (counts[idx] - 1)
        p, q = xy[a[idx]], xy[b[idx]]
        x, y = np.floor(p + (q - p) * t[:, None]).astype("i4").T
        tile[sl] = np.where(
            (x >= 0)
            & (x < 700000)
            & (y >= 0)
            & (y < 1000000)
            & (flags[idx] & FERRY == 0),
            (x // 10000) * 100 + y // 10000,
            65535,
        )
        cell[sl] = (9999 - y % 10000) * 10000 + x % 10000
    np.save(work / "positions.npy", np.argsort(tile, kind="stable").astype("u4"))
    np.save(
        work / "buckets.npy", np.r_[0, np.cumsum(np.bincount(tile, minlength=65536))]
    )
    (work / "spacing.json").write_text(json.dumps({"step_m": step}))
    print("Plan ready", flush=True)


def sample_tile(task):
    import neve

    path, work, key, lo, hi = task
    p = neve.open_pack(str(path))
    try:
        x0, y0 = (key // 100) * 10000, (key % 100) * 10000
        if p.shape != (10000, 10000) or p.geo.bounds != (
            x0,
            y0,
            x0 + 10000,
            y0 + 10000,
        ):
            raise ValueError(f"Unexpected tile extent {path.name}")
        pos = read(work, "positions")[lo:hi]
        cell = read(work, "cell")[pos]
        rows, cols = np.divmod(cell, 10000)
        vals = p.geo.sample(x0 + cols + 0.5, y0 + 9999.5 - rows).values
        tmp = work / "tiles" / f"{key}.tmp.npy"
        np.save(tmp, vals)
        tmp.replace(work / "tiles" / f"{key}.npy")
        return len(vals)
    finally:
        p.close()


def sample(folder, work, workers=6):
    import neve_rs

    folder, work = Path(folder), Path(work)
    (work / "tiles").mkdir(exist_ok=True)
    buckets = read(work, "buckets")
    files = [
        folder / name
        for name, _, _ in manifest_for(folder)["files"]
        if (folder / name).is_file()
    ]
    if not files:
        raise ValueError("No BNG packs found")
    x, y, _ = neve_rs.geo_bng_parse([f.stem for f in files])
    tasks = []
    for path, key in zip(files, ((x // 10000) * 100 + y // 10000).astype(int)):
        lo, hi = buckets[key : key + 2]
        if hi > lo and not (work / "tiles" / f"{key}.npy").exists():
            tasks.append((path, work, int(key), int(lo), int(hi)))
    start = time.monotonic()
    print("Sampling", len(tasks), "tiles", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(sample_tile, tasks), 1):
            if i % 20 == 0 or i == len(tasks):
                print(
                    i, "tiles in", round(time.monotonic() - start, 1), "s", flush=True
                )


def finish(folder, work, output, codec="delta", error_m=0.02):
    """Fail closed if any expected tile is incomplete. Publish manifest last."""
    from .codec import BLOCK, Profiles, encode
    from .source import GAP, STEEP, STRUCTURE

    folder, work, output = map(Path, (folder, work, output))
    heights, info, used = assemble(folder, work)
    length, offsets = read(output, "length"), read(output, "offsets")
    flags = np.load(output / "flags.npy") & 63
    missing = np.logical_or.reduceat(~np.isfinite(heights), offsets[:-1])
    flags[missing] |= GAP
    # Short spans can have a large apparent grade from raster quantisation alone.
    delta = np.abs(heights[offsets[1:] - 1] - heights[offsets[:-1]])
    steep = delta > np.maximum(length * 0.30, 1.5)
    flags[steep] |= STEEP
    np.save(output / "flags.npy", flags)
    encode(output, heights, codec, error_m)
    reader = Profiles(output, codec, error_m)
    error = 0.0
    for i in range(0, len(heights), BLOCK):
        expected = heights[i : i + BLOCK]
        got = reader.read(i, i + len(expected))
        if not np.array_equal(np.isnan(expected), np.isnan(got)):
            raise ValueError("Missing data changed during compression")
        error = max(
            error,
            float(
                np.max(np.abs(got - expected), where=np.isfinite(expected), initial=0)
            ),
        )
    reader.close()
    if error > error_m + 0.0001:
        raise ValueError("Profile error bound exceeded")
    land = (flags & FERRY) == 0

    def km(mask):
        return round(float(length[mask].sum(dtype=float)) / 1000, 3)

    manifest = {
        "format": 1,
        "codec": codec,
        "error_m": error_m,
        "osrm": "26.4.1",
        "dtm": info,
        "tiles": used,
        "nodes": len(read(output, "ids")),
        "spans": len(length),
        "geometries": int(np.count_nonzero(np.diff(read(output, "geometry"))) + 1),
        "states": len(read(output, "state_ids")),
        "turns": len(read(output, "successors")),
        "samples": len(heights),
        "valid_samples": int(np.isfinite(heights).sum()),
        "road_km": km(land),
        "ferry_km": km(~land),
        "complete_dtm_km": km(land & ~missing),
        "structure_km": km(land & (flags & STRUCTURE != 0)),
        "steep_km": km(land & steep),
        "profile_bytes": sum(
            p.stat().st_size
            for p in (
                output / "profiles.nrz",
                output / "blocks.npy",
                output / "profiles.nvpk",
            )
            if p.exists()
        ),
        "max_encoding_error_m": error,
        "attribution": [
            "© OpenStreetMap contributors (ODbL 1.0), https://www.openstreetmap.org/copyright",
            "Contains Environment Agency information © Environment Agency copyright and/or database right 2022. All rights reserved. Licensed under the Open Government Licence v3.0.",
        ],
    }
    for filename in ("source", "projection", "spacing", "provenance"):
        path = work / f"{filename}.json"
        if path.exists():
            manifest.update(json.loads(path.read_text()))
    tmp = output / "manifest.partial"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(output / "manifest.json")
    return manifest


def manifest_for(folder):
    import re

    path = folder / "dtm.json"
    if not path.exists():
        path = Path(__file__).with_name("compact-dtm.json")
    data = json.loads(path.read_text())
    names = [name for name, _, _ in data["files"]]
    if (
        not names
        or len(set(names)) != len(names)
        or not all(re.fullmatch(r"[A-Z]{2}\d{2}\.nvpk", n) for n in names)
    ):
        raise ValueError("Invalid pack manifest")
    return data


def assemble(folder, work):
    import neve_rs

    info = manifest_for(folder)
    files = info.pop("files")
    buckets = read(work, "buckets")
    positions = read(work, "positions")
    heights = np.full(len(positions), np.nan, dtype="f4")
    x, y, _ = neve_rs.geo_bng_parse([Path(f[0]).stem for f in files])
    used = 0
    for (name, _, size), k in zip(files, ((x // 10000) * 100 + y // 10000).astype(int)):
        if (folder / name).stat().st_size != size:
            raise ValueError(f"Incomplete pack {name}")
        lo, hi = buckets[k : k + 2]
        if hi > lo:
            values = read(work / "tiles", k)
            if values.shape != (hi - lo,):
                raise ValueError(f"Incomplete samples for {name}")
            heights[positions[lo:hi]] = values
            used += 1
    return heights, info, used
