"""Resumable national wind shelter preparation in 10 km BNG squares."""

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

from .buildings import _footprint_batches

SIZE = 10_000
MARGIN = 250
_RECORD = struct.Struct("<Id")


def partition_buildings(osm, directory):
    """Stream projected polygons once, duplicating border features into the halo."""
    import shapely as sh

    directory = Path(directory)
    directory.mkdir()
    total = 0
    for shapes, heights, _ in _footprint_batches(osm):
        bounds = sh.bounds(shapes)
        lo = np.floor((bounds[:, :2] - MARGIN) / SIZE).astype(int)
        hi = np.floor((bounds[:, 2:] + MARGIN) / SIZE).astype(int)
        chunks = {}
        for (x, y), (u, v), data, h in zip(lo, hi, sh.to_wkb(shapes), heights):
            record = _RECORD.pack(len(data), h) + data
            for i in range(max(x, 0), min(u + 1, 70)):
                for j in range(max(y, 0), min(v + 1, 100)):
                    chunks.setdefault(i * 100 + j, bytearray()).extend(record)
        for key, block in chunks.items():
            with (directory / f"{key}.wkb").open("ab") as f:
                f.write(block)
        total += len(shapes)
        if total % 1000000 < 50000:
            print("Projected footprints", total, file=sys.stderr, flush=True)
    if not total:
        raise ValueError("No building polygons in OSM extract")
    (directory / "complete").write_text(str(total))


def partition_roads(graph, directory, spacing=15):
    """Group subdivision centres by tile, retaining the original sample order."""

    from .road_wind import _locations, _select, fingerprint
    from .shelter import SCALE

    directory = Path(directory)
    directory.mkdir()
    spans = _select(graph, (-180, -90, 180, 90), spacing)
    np.save(directory / "spans.npy", spans)
    counts, cells, angles = [], [], []
    for start in range(0, len(spans), 250000):
        keys, angle, count = _locations(graph, spans[start : start + 250000], spacing)
        if np.any(keys < 0):
            raise ValueError("Road outside England BNG domain")
        counts.append(count)
        cells.append(keys)
        angles.append(angle)
    keys = np.concatenate(cells)
    np.save(directory / "count.npy", np.concatenate(counts))
    np.save(directory / "angle.npy", np.concatenate(angles))
    tile = (keys // SCALE // SIZE * 100 + keys % SCALE // SIZE).astype("i4")
    order = np.argsort(tile, kind="stable")
    np.save(directory / "order.npy", order)
    counts = np.bincount(tile)
    offset = 0
    for key in np.flatnonzero(counts):
        n = counts[key]
        np.save(directory / f"{key}.npy", keys[order[offset : offset + n]])
        offset += n
    info = {
        "graph": fingerprint(graph),
        "spacing_m": spacing,
        "spans": len(spans),
        "samples": len(keys),
        "tiles": int(np.count_nonzero(counts)),
    }
    (directory / "complete").write_text(json.dumps(info))
    print(info, file=sys.stderr, flush=True)


def _buildings(path):
    import shapely as sh

    blobs, heights = [], []
    if path.exists():
        with path.open("rb") as f:
            while header := f.read(_RECORD.size):
                n, h = _RECORD.unpack(header)
                blobs.append(f.read(n))
                heights.append(h)
    shapes = sh.from_wkb(blobs)
    return shapes, np.asarray(heights)


def _patches(x, y, a, b, chunks, radius):
    """Emit runs of chunks touched by a site and its surrounding square."""
    cy, cx = chunks
    xmin = np.maximum(0, x - a - radius)
    xmax = np.minimum(SIZE - 1, x - a + radius)
    ymin = np.maximum(0, b + SIZE - 1 - y - radius)
    ymax = np.minimum(SIZE - 1, b + SIZE - 1 - y + radius)
    valid = (xmin <= xmax) & (ymin <= ymax)
    if not valid.any():
        return
    # 2D difference array, one rectangle per site. Prefix sums give the union.
    d = np.zeros(((SIZE - 1) // cy + 2, (SIZE - 1) // cx + 2), dtype="i4")
    for row, s in ((ymin[valid] // cy, 1), (ymax[valid] // cy + 1, -1)):
        np.add.at(d, (row, xmin[valid] // cx), s)
        np.add.at(d, (row, xmax[valid] // cx + 1), -s)
    covered = d.cumsum(0).cumsum(1)[:-1, :-1] > 0
    for j in np.flatnonzero(covered.any(1)):
        for start, end in np.flatnonzero(
            np.diff(np.r_[False, covered[j], False])
        ).reshape(-1, 2):
            yield (
                slice(j * cy, min((j + 1) * cy, SIZE)),
                slice(start * cx, min(end * cx, SIZE)),
            )


def _read(packs, x0, y0, x, y, radius):
    import neve

    size = SIZE + 2 * MARGIN
    result = np.full((3, size, size), np.nan, dtype="f4")
    for a in range(x0 - SIZE, x0 + SIZE + 1, SIZE):
        for b in range(y0 - SIZE, y0 + SIZE + 1, SIZE):
            if not np.any(
                (x >= a - radius)
                & (x < a + SIZE + radius)
                & (y >= b - radius)
                & (y < b + SIZE + radius)
            ):
                continue
            dr, dc = MARGIN + y0 - b, MARGIN + a - x0
            patches = {}
            for layer, arr in zip(("dtm", "dsm_first", "vom"), result):
                path = packs.tiles.get((layer, a, b))
                if not path:
                    continue
                with neve.open_pack(str(path)) as pack:
                    if pack.shape != (SIZE, SIZE) or pack.geo.bounds != (
                        a,
                        b,
                        a + SIZE,
                        b + SIZE,
                    ):
                        raise ValueError(f"Bad extent in {path.name}")
                    if pack.chunks not in patches:
                        patches[pack.chunks] = list(
                            _patches(x, y, a, b, pack.chunks, radius)
                        )
                    for rows, cols in patches[pack.chunks]:
                        r, s = max(0, rows.start + dr), min(size, rows.stop + dr)
                        c, t = max(0, cols.start + dc), min(size, cols.stop + dc)
                        if r < s and c < t:
                            arr[r:s, c:t] = pack.read(
                                (slice(r - dr, s - dr), slice(c - dc, t - dc)),
                                threads=1,
                            )
    return result


def _raster(packs, x0, y0, x, y, path, radius):
    import shapely as sh
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    shapes, h = _buildings(path)
    missing = np.flatnonzero(~np.isfinite(h))
    u, v = (
        np.floor(sh.get_coordinates(sh.point_on_surface(shapes[missing]))).astype(int).T
    )
    size = SIZE + 2 * MARGIN
    left, top = x0 - MARGIN, y0 + SIZE + MARGIN
    inside = (u >= left) & (u < left + size) & (v >= top - size) & (v < top)
    z = _read(packs, x0, y0, np.r_[x, u[inside]], np.r_[y, v[inside]], radius)
    if len(missing):
        samples = np.empty((3, len(missing)), dtype="f4")
        samples[:, inside] = z[:, top - 1 - v[inside], u[inside] - left]
        if not inside.all():
            samples[:, ~inside] = packs.read(u[~inside], v[~inside])
        ground, roof, vom = samples
        rise = roof - ground
        ok = np.isfinite(rise) & (rise >= 2) & (rise <= 500) & ~(vom >= 2.5)
        h[missing[ok]] = rise[ok]
    order = np.argsort(h)[: np.isfinite(h).sum()]
    block = None
    if len(order):
        block = rasterize(
            ((shapes[i], round(10 * h[i])) for i in order),
            out_shape=(size, size),
            transform=from_origin(left, top, 1, 1),
            dtype="uint16",
        )
    return z, block


def compute_tile(packs, directory, key, radius=110, osm=True):
    """Sample each distinct cell once, restoring duplicates for the merge."""
    from .shelter import MISSING, RADII, SCALE, SECTORS, _rays, exposure

    if not 30 <= radius <= MARGIN:
        raise ValueError("Invalid wind radius")
    directory = Path(directory)
    keys = np.load(directory / "sites" / f"{key}.npy")
    cells, inverse = np.unique(keys, return_inverse=True)
    x, y = np.divmod(cells, SCALE)
    i, j = divmod(int(key), 100)
    x0, y0 = i * SIZE, j * SIZE
    if osm:
        z, block = _raster(
            packs,
            x0,
            y0,
            x,
            y,
            directory / "footprints" / f"{key}.wkb",
            int(np.ceil(radius)),
        )
    else:
        z, block = _read(packs, x0, y0, x, y, int(np.ceil(radius))), None
    radii = 5 + (RADII - 5) * ((radius - 5) / 105)
    east, north = _rays(radii)
    size = SIZE + 2 * MARGIN
    base = (y0 + SIZE + MARGIN - 1 - y) * size + x - x0 + MARGIN
    table = np.empty((len(x), SECTORS), "u1")
    for k in range(0, len(x), 8192):
        sl = slice(k, k + 8192)
        idx = base[sl, None, None] + (east - north * size)
        layers = [arr.ravel()[idx] for arr in z]
        ground = z[0].ravel()[base[sl]]
        heights = block.ravel()[idx] * 0.1 if block is not None else None
        if heights is not None:
            heights = heights.astype("f4")
        factors = exposure(ground, *layers, buildings=heights, radii=radii)
        table[sl] = np.where(np.isfinite(factors), np.rint(200 * factors), MISSING)
    return table[inverse.ravel()], len(cells)


def checkpoint(packs, directory, key, radius=110, osm=True):
    """Write a tile atomically. The work directory belongs to a single build."""

    start = time.monotonic()
    directory = Path(directory)
    dest = directory / "tiles" / f"{key}.npz"
    if dest.exists():
        return key, 0, 0
    table, cells = compute_tile(packs, directory, key, radius, osm)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, table=table, cells=cells)
    tmp.replace(dest)
    return key, len(table), round(time.monotonic() - start, 2)


def _aggregate(rows, angles, counts):
    """Apply the same upwind interpolation and validity rule as Shelter.lookup."""
    from .shelter import MISSING, SECTORS

    starts = counts.cumsum() - counts
    table = np.empty((len(counts), SECTORS), "u1")
    idx = np.arange(len(angles))
    for sector in range(SECTORS):
        position = ((angles + sector * 360 / SECTORS) % 360) * (SECTORS / 360)
        j = np.floor(position).astype(int)
        w = position - j
        a, b = rows[idx, j % SECTORS], rows[idx, (j + 1) % SECTORS]
        valid = (a != MISSING) & ((b != MISSING) | (w == 0))
        values = ((1 - w) * a + w * b) / 200
        n = np.add.reduceat(valid.astype(int), starts)
        total = np.add.reduceat(np.where(valid, values, 0), starts)
        table[:, sector] = np.where(
            n * 2 >= counts, np.rint(200 * total / np.maximum(n, 1)), MISSING
        )
    return table


def _keys(directory):
    return sorted(int(p.stem) for p in (directory / "sites").glob("[0-9]*.npy"))


def assemble(graph, directory, radius=110, osm=True):
    """Merge completed tiles in subdivision order. Spans may straddle tiles."""

    from .road_wind import RoadShelter, fingerprint
    from .shelter import MISSING, SECTORS, Shelter

    directory = Path(directory)
    sites = directory / "sites"
    meta = json.loads((sites / "complete").read_text())
    if meta.pop("graph") != fingerprint(graph):
        raise ValueError("Wind workspace graph mismatch")
    keys = _keys(directory)
    if len(keys) != meta["tiles"]:
        raise ValueError("Incomplete site list")
    order = np.load(sites / "order.npy", mmap_mode="r")
    counts = np.load(sites / "count.npy", mmap_mode="r")
    angles = np.load(sites / "angle.npy", mmap_mode="r")
    spans = np.load(sites / "spans.npy")
    if not (
        len(order) == len(angles) == counts.sum() == meta["samples"]
        and len(spans) == len(counts) == meta["spans"]
    ):
        raise ValueError("Inconsistent wind workspace")
    rows = np.empty((len(order), SECTORS), "u1")
    offset = cells = 0
    for key in keys:
        with np.load(directory / "tiles" / f"{key}.npz") as data:
            table = data["table"]
            n = len(np.load(sites / f"{key}.npy", mmap_mode="r"))
            if table.dtype != np.dtype("u1") or table.shape != (n, SECTORS):
                raise ValueError(f"Bad wind tile {key}")
            rows[order[offset : offset + n]] = table
            offset += n
            cells += int(data["cells"])
    if offset != len(order):
        raise ValueError("Incomplete wind coverage")
    table = np.empty((len(spans), SECTORS), "u1")
    offset = 0
    for start in range(0, len(spans), 250000):
        sl = slice(start, start + 250000)
        end = offset + counts[sl].sum()
        table[sl] = _aggregate(rows[offset:end], angles[offset:end], counts[sl])
        offset = end
    valid = table != MISSING
    if not valid.any():
        raise ValueError("No LiDAR coverage for requested roads")
    meta.update(
        radius_m=radius,
        cells=cells,
        valid_fraction=float(valid.mean()),
        complete_spans=int(valid.all(1).sum()),
        unsupported_spans=int((~valid.any(1)).sum()),
        osm_buildings=bool(osm),
    )
    return RoadShelter(graph, Shelter(spans, table), meta)


def _settings(graph, packs, spacing, radius, osm):
    import hashlib

    from .road_wind import fingerprint
    from .shelter import _projection

    digest = hashlib.sha256()
    for key, p in sorted(packs.tiles.items()):
        st = p.stat()
        digest.update(repr((key, st.st_size, st.st_mtime_ns)).encode())
    osm_hash = None
    if osm:
        with Path(osm).open("rb") as f:
            osm_hash = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "graph": fingerprint(graph),
        "spacing": spacing,
        "radius": radius,
        "osm": osm_hash,
        "projection": _projection().description,
        "inventory": digest.hexdigest(),
        "version": 1,
    }


def build_country(
    graph, root, directory, *, osm=None, spacing=15, radius=110, workers=1
):
    """Prepare a wind index for every eligible span in a graph."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .shelter import _Packs

    if not 30 <= radius <= MARGIN or not 1 <= spacing <= 100 or workers < 1:
        raise ValueError("Invalid wind radius, spacing or workers")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    packs = _Packs(root)
    settings = _settings(graph, packs, spacing, radius, osm)
    stamp = directory / "inputs.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != settings:
            raise ValueError("Wind inputs changed. Use a new work directory.")
    elif any(directory.iterdir()):
        raise ValueError("Use an empty wind work directory")
    else:
        stamp.write_text(json.dumps(settings))
    for name in ["sites", "footprints"] if osm else ["sites"]:
        dest = directory / name
        if not (dest / "complete").is_file():
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=directory) as tmp:
                target = Path(tmp) / name
                if name == "sites":
                    partition_roads(graph, target, spacing)
                else:
                    partition_buildings(osm, target)
                target.replace(dest)
    (directory / "tiles").mkdir(exist_ok=True)
    keys = _keys(directory)
    pending = [k for k in keys if not (directory / "tiles" / f"{k}.npz").exists()]
    if pending:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(packs, directory, radius, bool(osm)),
        ) as pool:
            jobs = [pool.submit(_worker, key) for key in pending]
            for i, job in enumerate(as_completed(jobs), 1):
                key, n, elapsed = job.result()
                print(
                    f"{len(keys) - len(pending) + i}/{len(keys)} tile {key}, {n} samples, {elapsed:g} s",
                    file=sys.stderr,
                    flush=True,
                )
    return assemble(graph, directory, radius, bool(osm))


def _init_worker(packs, directory, radius, osm):
    global _worker_args
    _worker_args = (packs, directory, radius, osm)


def _worker(key):
    packs, directory, radius, osm = _worker_args
    return checkpoint(packs, directory, key, radius, osm)
