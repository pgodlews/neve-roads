"""Export a v1 graph into self-contained cells with stable OSRM identities."""

import hashlib
import json
from pathlib import Path

import numpy as np
import zstandard as zstd

from .graph import Graph
from .source import FERRY
from .tiles import COLUMNS, HEADER, HEIGHT, MAGIC, WIDTH, bounds, expand


def groups(graph):
    """Cover each land span's bounding box. Repeat whole geometries at seams."""
    # The origin is (-180, -90). Compute in integer microdegrees.
    x, y = graph.coords.T
    cell = ((x + 180_000_000) // WIDTH) * 2048 + ((y + 90_000_000) // HEIGHT)
    a, b = cell[graph.src], cell[graph.dst]
    land = (graph.flags & FERRY) == 0
    geom = graph.geometry
    extra = []
    pairs = [(a[land].astype("u8") << 32) | geom[land].astype("u8")]
    for i in np.flatnonzero(land & (a != b)):
        x0, y0 = divmod(int(a[i]), 2048)
        x1, y1 = divmod(int(b[i]), 2048)
        # Pack one uint64 per additional (cell, geometry) pair below.
        for col in range(min(x0, x1), max(x0, x1) + 1):
            for row in range(min(y0, y1), max(y0, y1) + 1):
                key = col * 2048 + row
                if key != a[i]:
                    extra.append((key << 32) | int(geom[i]))
    if extra:
        pairs.append(np.array(extra, dtype="u8"))
    if not land.any():
        raise ValueError("No land spans")
    # Keep sea crossings with coastal cells, never create coverage at sea.
    ferries = np.flatnonzero(~land)
    if ferries.size:
        coast = np.unique(np.concatenate([a[land], b[land]]))
        links = []
        for i in ferries:

            def distance(key):
                return (coast // 2048 - key // 2048) ** 2 + (
                    coast % 2048 - key % 2048
                ) ** 2

            da, db = distance(a[i]), distance(b[i])
            nearest = coast[np.minimum(da, db).argmin()]
            for key in {a[i], b[i], nearest}:
                if key in coast:
                    links.append((int(key) << 32) | int(geom[i]))
        pairs.append(np.array(links, dtype="u8"))
    packed = np.unique(np.concatenate(pairs))
    cells, starts = np.unique(packed >> 32, return_index=True)
    for code, ids in zip(cells, np.split(packed.astype("u4"), starts[1:])):
        yield divmod(int(code), 2048), ids


def export_tiles(source, destination):
    """The national export is an offline operation, independent of OSRM and LiDAR."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("Use an empty export directory")
    fingerprint = hashlib.sha256()
    for path in sorted(
        [*source.glob("*.npy"), source / "manifest.json", source / "profiles.nrz"]
    ):
        with path.open("rb") as f:
            fingerprint.update(hashlib.file_digest(f, "sha256").digest())
    with Graph(source) as g:
        if g.metadata["codec"] != "delta":
            raise ValueError("Tile export requires a delta graph")
        meta = {
            k: g.metadata[k]
            for k in (
                "dtm",
                "osrm",
                "step_m",
                "pbf_timestamp",
                "attribution",
                "pbf_sha256",
                "osrm_sha256",
                "road_km",
                "spans",
                "states",
                "turns",
                "nodes",
                "samples",
            )
            if k in g.metadata
        }
        error = float(g.metadata.get("error_m", 0.02))
        catalog = {
            "format": "neve-roads-tiles-v1",
            "build": fingerprint.hexdigest(),
            "error_m": error,
            "source": meta,
            "tiles": [],
        }
        # Reuse the exact uint16 height codes from the source with no float round trip.
        z = zstd.ZstdDecompressor()
        profiles = g.profiles
        heights = np.empty(int(g.offsets[-1]), "<u2")
        cursor = 0
        for start, end in zip(profiles.offsets[:-1], profiles.offsets[1:]):
            delta = np.frombuffer(z.decompress(profiles.data[start:end]), "<u2")
            heights[cursor : cursor + len(delta)] = delta.cumsum(dtype="u2")
            cursor += len(delta)
        if cursor != len(heights):
            raise ValueError("Unexpected height count")
        state_g = g.state_geometry & 0x7FFFFFFF
        by_geom = np.argsort(state_g, kind="stable")
        offsets = np.r_[
            0, np.bincount(state_g, minlength=len(g.geometry_offsets) - 1).cumsum()
        ]
        compressor = zstd.ZstdCompressor(level=7, write_checksum=True)
        seen = np.zeros(len(g.geometry_offsets) - 1, bool)
        print("Indexing geometry", flush=True)
        for (x, y), geoms in groups(g):
            seen[geoms] = True
            s = expand(g.geometry_offsets, geoms)
            nodes, inv = np.unique(
                np.concatenate([g.src[s], g.dst[s]]), return_inverse=True
            )
            states = np.sort(by_geom[expand(offsets, geoms)])
            targets = g.state_ids[g.successors[expand(g.turn_offsets, states)]]
            h = heights[expand(g.offsets, s)]
            arrays = [
                g.ids[nodes],
                g.coords[nodes, 0],
                g.coords[nodes, 1],
                s,
                inv[: len(s)],
                inv[len(s) :],
                g.geometry[s],
                g.length[s],
                g.flags[s],
                g.directions[s],
                g.offsets[s + 1] - g.offsets[s],
                g.state_ids[states],
                g.state_geometry[states],
                g.turn_offsets[states + 1] - g.turn_offsets[states],
                targets,
                np.diff(h, prepend=np.uint16(0)),
            ]
            raw = b"".join(
                np.asarray(v, dtype=dtype).tobytes()
                for v, (_, dtype, _) in zip(arrays, COLUMNS, strict=True)
            )
            head = HEADER.pack(
                MAGIC,
                fingerprint.digest(),
                x,
                y,
                error,
                len(nodes),
                len(s),
                len(states),
                len(targets),
                len(h),
            )
            data = head + compressor.compress(raw)
            name = f"{x}-{y}"
            folder = destination / "tiles" / str(x)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (name + ".nrt")).write_bytes(data)
            catalog["tiles"].append(
                {
                    "id": name,
                    "bbox": bounds(x, y),
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "spans": len(s),
                    "samples": len(h),
                }
            )
            if len(catalog["tiles"]) % 100 == 0:
                print(len(catalog["tiles"]), "tiles", flush=True)
        if not np.all(seen[g.geometry]):
            raise ValueError("Missing geometry")
        (destination / "catalog.json").write_text(
            json.dumps(catalog, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        print(
            len(catalog["tiles"]), sum(t["bytes"] for t in catalog["tiles"]), flush=True
        )
        return catalog
