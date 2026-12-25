"""Névé Roads spatial tiles and downloadable subsets."""

import hashlib
import json
import re
import struct
import tempfile
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import zstandard as zstd

from .source import FERRY
from .topology import keys

WIDTH, HEIGHT = 200_000, 125_000
MAGIC = b"NRT1"
HEADER = struct.Struct("<4s32sHHd5I")
# Column name, little-endian type, index of its count in the header.
COLUMNS = [
    ("ids", "<u8", 0),
    ("lon", "<i4", 0),
    ("lat", "<i4", 0),
    ("spans", "<u4", 1),
    ("src", "<u4", 1),
    ("dst", "<u4", 1),
    ("geometry", "<u4", 1),
    ("length", "<f4", 1),
    ("flags", "u1", 1),
    ("directions", "u1", 1),
    ("counts", "<u4", 1),
    ("state_ids", "<u4", 2),
    ("state_geometry", "<u4", 2),
    ("degrees", "<u4", 2),
    ("targets", "<u4", 3),
    ("delta", "<u2", 4),
]


def bounds(x, y):
    return [
        round(n, 6)
        for n in (
            x * WIDTH / 1e6 - 180,
            y * HEIGHT / 1e6 - 90,
            (x + 1) * WIDTH / 1e6 - 180,
            (y + 1) * HEIGHT / 1e6 - 90,
        )
    ]


def expand(offsets, indices):
    """Concatenate integer ranges [offsets[i],offsets[i+1]) in supplied order."""
    starts = offsets[indices].astype("i8")
    counts = offsets[indices + 1] - starts
    ends = np.cumsum(counts)
    return np.arange(int(counts.sum())) + np.repeat(starts - ends + counts, counts)


BUNDLE = struct.Struct("<4sI")
FORMAT = "neve-roads-tiles-v1"
ROOT = "https://huggingface.co/datasets/pgodlews/neve-roads-england/resolve/"
REVISION = "27324870aec2c5242fafcb92e60a03fceb22f2e3"
MAX_TILE = 64 << 20


def _validate_catalog(c):
    if (
        c["format"] != FORMAT
        or not re.fullmatch("[0-9a-f]{64}", c["build"])
        or not 0.02 <= c["error_m"] <= 0.50
        or not c["tiles"]
    ):
        raise ValueError("Invalid tile catalog")
    seen = set()
    for t in c["tiles"]:
        name = t["id"]
        if (
            not re.fullmatch(r"[0-9]{1,4}-[0-9]{1,4}", name)
            or name in seen
            or bounds(*map(int, name.split("-"))) != t["bbox"]
            or not isinstance(t["bytes"], int)
            or not HEADER.size < t["bytes"] <= MAX_TILE
            or not re.fullmatch("[0-9a-f]{64}", t["sha256"])
        ):
            raise ValueError("Invalid tile entry")
        seen.add(name)


def select(catalog, bbox):
    """Select all whole cells with positive-area intersection in WGS84."""
    _validate_catalog(catalog)
    w, s, e, n = map(float, bbox)
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("Expected west, south, east, north in degrees")
    chosen = []
    for tile in catalog["tiles"]:
        left, bottom, right, top = tile["bbox"]
        if left < e and right > w and bottom < n and top > s:
            chosen.append(tile)
    if not chosen:
        raise ValueError("No tiles intersect the selection")
    return {**catalog, "tiles": chosen, "selection": [w, s, e, n]}


def _verify(raw, entry, cat):
    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {entry['id']}")
    magic, build, x, y, error, *_ = HEADER.unpack_from(raw)
    if (
        magic != MAGIC
        or build.hex() != cat["build"]
        or entry["id"] != f"{x}-{y}"
        or error != cat["error_m"]
    ):
        raise ValueError("Wrong tile or incompatible graph snapshot")


def _remote(url, limit):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as f:
                data = f.read(limit + 1)
            if len(data) > limit:
                raise ValueError("Oversized response")
            return data
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download(bbox, output, *, directory=None):
    """Assemble a verified offline bundle from the public release or a local export."""
    root = ROOT + REVISION + "/"

    def fetch(relative, limit):
        if directory is not None:
            return (Path(directory) / relative).read_bytes()
        return _remote(root + relative, limit)

    catalog = select(json.loads(fetch("catalog.json", 4 << 20)), bbox)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    header = json.dumps(catalog, ensure_ascii=False, separators=(",", ":")).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream:
            stream.write(BUNDLE.pack(b"NRB1", len(header)))
            stream.write(header)
            for entry in catalog["tiles"]:
                name = entry["id"]
                raw = fetch(f"tiles/{name.split('-')[0]}/{name}.nrt", entry["bytes"])
                _verify(raw, entry, catalog)
                stream.write(raw)
        path.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def decode(raw):
    """Read the fixed schema only. Never deserialize executable data."""
    if len(raw) <= HEADER.size or len(raw) > MAX_TILE:
        raise ValueError("Wrong tile length")
    magic, _build, _x, _y, error, *sizes = HEADER.unpack_from(raw)
    n, m, _k, r, h = sizes
    if magic != MAGIC or not 0.02 <= error <= 0.5 or not n or not m:
        raise ValueError("Invalid tile header")
    size = sum(sizes[i] * np.dtype(dtype).itemsize for _, dtype, i in COLUMNS)
    payload = raw[HEADER.size :]
    if size > MAX_TILE or zstd.frame_content_size(payload) != size:
        raise ValueError("Unexpected decompressed size")
    frame = zstd.ZstdDecompressor(max_window_size=65536).decompress(
        payload, max_output_size=size, allow_extra_data=False
    )
    col = {}
    offset = 0
    for name, dtype, i in COLUMNS:
        values = np.frombuffer(frame, dtype, count=sizes[i], offset=offset)
        col[name] = values
        offset += values.nbytes
    if (
        col["counts"].min() < 2
        or int(col["counts"].sum()) != h
        or int(col["degrees"].sum()) != r
        or max(col["src"].max(), col["dst"].max()) >= n
        or not np.isfinite(col["length"]).all()
        or (col["length"] < 0).any()
        or not np.isin(col["directions"], [1, 2, 3]).all()
        or any(
            (col[key][1:] <= col[key][:-1]).any()
            for key in ["ids", "spans", "state_ids"]
        )
        or (col["geometry"][1:] < col["geometry"][:-1]).any()
    ):
        raise ValueError("Invalid graph columns")
    col["q"] = col.pop("delta").cumsum(dtype="<u2")
    return col


class TileProfiles:
    def __init__(self, values, error):
        self.values = values
        self.scale = 0.5 / error

    def read(self, start, end):
        q = self.values[start:end]
        return np.where(q == 65535, np.nan, q.astype(float) / self.scale - 200)

    def close(self):
        pass


def _load(path):
    with path.open("rb") as f:
        prefix = f.read(BUNDLE.size)
        if prefix[:4] == MAGIC:
            raw = prefix + f.read(MAX_TILE)
            tile = decode(raw)
            _, build, x, y, error, *_ = HEADER.unpack_from(raw)
            return {
                "build": build.hex(),
                "error_m": error,
                "tiles": [{"id": f"{x}-{y}"}],
            }, [tile]
        if len(prefix) != BUNDLE.size or prefix[:4] != b"NRB1":
            raise ValueError("Expected a road bundle or tile")
        length = BUNDLE.unpack(prefix)[1]
        if length > 4 << 20:
            raise ValueError("Oversized bundle header")
        c = json.loads(f.read(length))
        _validate_catalog(c)
        tiles = []
        for t in c["tiles"]:
            raw = f.read(t["bytes"])
            _verify(raw, t, c)
            tiles.append(decode(raw))
        if f.read(1):
            raise ValueError("Unexpected trailing bytes")
        return c, tiles


def _offsets(counts):
    return np.r_[0, np.cumsum(counts, dtype="i8")]


def attach(graph, path):
    """Join original span, OSM and OSRM IDs. Local indices are snapshot-specific."""
    c, tiles = _load(path)

    def cat(key):
        return np.concatenate([t[key] for t in tiles])

    graph.ids, first, inv = np.unique(
        cat("ids"), return_index=True, return_inverse=True
    )
    graph.coords = np.column_stack([cat(k)[first] for k in ("lon", "lat")])
    graph.span_ids, keep = np.unique(cat("spans"), return_index=True)
    bases = np.repeat(
        _offsets([len(t["ids"]) for t in tiles])[:-1], [len(t["spans"]) for t in tiles]
    )
    graph.src = inv[bases[keep] + cat("src")[keep]].astype("u4")
    graph.dst = inv[bases[keep] + cat("dst")[keep]].astype("u4")
    for key in ("length", "flags", "directions"):
        setattr(graph, key, cat(key)[keep])
    k = keys(graph.src, graph.dst)
    graph.order = np.argsort(k, kind="stable").astype("u4")
    graph.key = k[graph.order]
    counts = cat("counts")
    graph.offsets = _offsets(counts[keep])
    graph.profiles = TileProfiles(
        cat("q")[expand(_offsets(counts), keep)], c["error_m"]
    )
    geom = cat("geometry")[keep]
    graph.geometry_ids, graph.geometry, counts = np.unique(
        geom, return_inverse=True, return_counts=True
    )
    graph.geometry_offsets = _offsets(counts)
    graph.state_ids, index = np.unique(cat("state_ids"), return_index=True)
    bits = cat("state_geometry")[index]
    ids = bits & 0x7FFFFFFF
    local = np.searchsorted(graph.geometry_ids, ids)
    if (local >= len(graph.geometry_ids)).any() or (
        graph.geometry_ids[local] != ids
    ).any():
        raise ValueError("Missing state geometry")
    graph.state_geometry = local.astype("u4") | (bits & 0x80000000)
    degrees = cat("degrees")
    targets = cat("targets")[expand(_offsets(degrees), index)]
    pos = np.searchsorted(graph.state_ids, targets)
    ok = pos < len(graph.state_ids)
    ok[ok] &= graph.state_ids[pos[ok]] == targets[ok]
    graph.successors = pos[ok].astype("u4")
    graph.turn_offsets = _offsets(ok)[_offsets(degrees[index])]
    graph.metadata = {
        "format": FORMAT,
        "build": c["build"],
        "error_m": c["error_m"],
        "source": c.get("source", {}),
        "tiles": [t["id"] for t in c["tiles"]],
        "nodes": len(graph.ids),
        "spans": len(graph.src),
        "states": len(index),
        "turns": len(graph.successors),
        "samples": int(graph.offsets[-1]),
        "road_km": round(
            graph.length[(graph.flags & FERRY) == 0].sum(dtype=float) / 1000, 3
        ),
    }
