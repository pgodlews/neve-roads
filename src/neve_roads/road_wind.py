"""Wind exposure per road span, indexed against a specific road graph."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import wind_codec
from .shelter import SECTORS, Shelter, _Packs, _projection, build_cells, cells
from .source import BRIDGE, COVERED, FERRY, TUNNEL


def fingerprint(g):
    h = hashlib.sha256()
    for a in (g.src, g.dst, g.coords, g.flags):
        h.update(np.ascontiguousarray(a).view("u1"))
    return h.hexdigest()


class RoadShelter:
    def __init__(self, graph, index, metadata):
        if index.keys[0] < 0 or index.keys[-1] >= len(graph.src):
            raise ValueError("Span index outside graph")
        self.graph, self.index, self.metadata = graph, index, metadata
        self.profile = "lossless"

    def save(self, path, *, profile=wind_codec.DEFAULT):
        """Write a v2 sidecar. Omit the sidecar entirely for terrain-only routing."""
        wind_codec.write(
            path, self.index, profile, fingerprint(self.graph), self.metadata
        )

    @classmethod
    def load(cls, graph, path):
        with Path(path).open("rb") as f:
            legacy = f.read(4) == b"PK\x03\x04"
        if not legacy:
            index, meta, profile = wind_codec.read(
                path, fingerprint(graph), len(graph.src)
            )
            obj = cls(graph, index, meta)
            obj.profile = profile
            return obj
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1 or str(data["graph"]) != fingerprint(graph):
                raise ValueError("Wind index version or graph mismatch")
            return cls(
                graph,
                Shelter(data["spans"], data["table"]),
                json.loads(str(data["metadata"])),
            )

    def factors_for_spans(self, spans, east, north, average=False):
        bearing = np.degrees(np.arctan2(-east, -north))
        return self.index.lookup(spans, bearing, average=average)


def build_road_shelter(
    graph, root, bbox, *, osm=None, radius=110, spacing=15, workers=1
):
    """Sample all span midpoints in bbox, averaging along subdivided long spans."""
    spans = _select(graph, bbox, spacing)
    keys, angle, count = _locations(graph, spans, spacing)
    offsets = count.cumsum() - count
    buildings = None
    if osm:
        from .buildings import Buildings

        buildings = Buildings.from_osm(osm, _Packs(root))
    cache = build_cells(
        root, keys[keys >= 0], workers, buildings=buildings, radius=radius
    )
    table = np.empty((len(spans), SECTORS), "u1")
    for sector in range(SECTORS):
        a = cache.lookup(keys, angle + sector * 360 / SECTORS)
        n = np.add.reduceat(np.isfinite(a).astype(int), offsets)
        total = np.add.reduceat(np.nan_to_num(a), offsets)
        table[:, sector] = np.where(
            n * 2 >= count, np.rint(200 * total / np.maximum(n, 1)), 255
        )
    meta = {
        "bbox": list(bbox),
        "radius_m": radius,
        "spacing_m": spacing,
        "spans": len(spans),
        "cells": len(cache.keys),
        "valid_fraction": float(np.mean(table != 255)),
        "buildings": buildings.counts if buildings else {},
    }
    if not np.any(table != 255):
        raise ValueError("No LiDAR coverage for requested roads")
    return RoadShelter(graph, Shelter(spans, table), meta)


def _select(graph, bbox, spacing):
    west, south, east, north = bbox
    if not (
        -180 <= west < east <= 180
        and -90 <= south < north <= 90
        and 1 <= spacing <= 100
    ):
        raise ValueError("Invalid bounds or spacing")
    selected = []
    for j in range(0, len(graph.src), 500000):
        sl = slice(j, j + 500000)
        x, y = (
            graph.coords[graph.src[sl]].astype(float) + graph.coords[graph.dst[sl]]
        ).T * 0.5e-6
        valid = (x >= west) & (x <= east) & (y >= south) & (y <= north)
        selected.append(
            j
            + np.flatnonzero(
                valid & ((graph.flags[sl] & (BRIDGE | COVERED | TUNNEL | FERRY)) == 0)
            )
        )
    spans = np.concatenate(selected)
    if not len(spans):
        raise ValueError("No matching road spans")
    return spans


def _locations(graph, spans, spacing):
    count = np.maximum(1, np.ceil(graph.length[spans] / spacing).astype(int))
    offsets = count.cumsum() - count
    ix = np.repeat(np.arange(len(spans)), count)
    p = graph.coords[graph.src[spans]] * 1e-6
    q = graph.coords[graph.dst[spans]] * 1e-6
    t = (np.arange(len(ix)) - offsets[ix] + 0.5) / count[ix]
    lon, lat = (p[ix] + t[:, None] * (q - p)[ix]).T
    keys = cells(lon, lat)
    x, y = _projection().transform(lon, lat)
    u, v = _projection().transform(lon, lat + 1e-4)
    angle = np.degrees(np.arctan2(u - x, v - y))
    return keys, angle, count
