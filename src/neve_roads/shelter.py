"""Experimental, static wind shelter from 1 m British National Grid LiDAR.

The coefficients are scenarios, not measurements of wind at car height.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

SECTORS = 16
RADII = np.array([5, 8, 12, 16, 22, 30, 42, 58, 80, 110])
MISSING = 255
SCALE = 1_000_000


def _rays(radii=RADII):
    azimuth = np.arange(SECTORS) * (2 * np.pi / SECTORS)
    return np.rint(
        np.stack([np.sin(azimuth), np.cos(azimuth)])[:, :, None] * radii
    ).astype(int)


def exposure(ground, terrain, surface, vegetation, *, buildings=None, radii=RADII):
    """Estimate speed fractions from (site, compass sector, radius) arrays."""
    # Treat a canopy as partially permeable, never discount ground relief.
    height = np.maximum(0.0, surface - terrain)
    canopy = np.where(np.isfinite(vegetation) & (vegetation >= 2.5), vegetation, 0.0)
    obstacle = terrain + height - 0.5 * np.minimum(height, canopy)
    if buildings is not None:
        # An extruded footprint is a solid lower bound on local surface
        # height. Do not count the same roof twice.
        obstacle = np.where(
            buildings > 0, np.fmax(obstacle, terrain + buildings), obstacle
        )
    slope = (obstacle - ground[:, None, None] - 1.5) / radii
    valid = np.isfinite(slope)
    peak = np.max(np.where(valid, slope, 0.0), axis=-1).clip(min=0.0)
    # Half of the open-to-sheltered range at a 1:4 horizon slope.
    speed = 0.15 + 0.60 / (1 + 4 * peak)
    speed[valid.sum(axis=-1) < 8] = np.nan
    # Smooth nearby directions, ignoring missing neighbours.
    left, right = np.roll(speed, 1, axis=1), np.roll(speed, -1, axis=1)
    return (
        0.5 * speed
        + 0.25 * np.where(np.isfinite(left), left, speed)
        + 0.25 * np.where(np.isfinite(right), right, speed)
    )


class _Packs:
    def __init__(self, root):
        import neve_rs

        self.tiles = {}
        for layer in ("dtm", "dsm_first", "vom"):
            files = sorted((Path(root) / layer).glob("*.nvpk"))
            if not files:
                if layer == "vom":
                    continue
                raise ValueError(f"No {layer} packs")
            x, y, size = neve_rs.geo_bng_parse([p.stem for p in files])
            if not np.all(size == 10000):
                raise ValueError("Expected 10 km BNG tiles")
            for a, b, path in zip(x, y, files):
                self.tiles[layer, int(a), int(b)] = path

    def read(self, x, y):
        import neve

        xx, yy = x.ravel(), y.ravel()
        result = np.full((3, len(xx)), np.nan, "f4")
        keys = (xx // 10000) * 1000 + yy // 10000
        for key in np.unique(keys):
            a, b = divmod(int(key), 1000)
            a, b = a * 10000, b * 10000
            idx = np.flatnonzero(keys == key)
            for i, layer in enumerate(("dtm", "dsm_first", "vom")):
                path = self.tiles.get((layer, a, b))
                if not path:
                    continue
                pack = neve.open_pack(str(path))
                try:
                    if pack.shape != (10000, 10000) or pack.geo.bounds != (
                        a,
                        b,
                        a + 10000,
                        b + 10000,
                    ):
                        raise ValueError(f"Bad extent in {path.name}")
                    result[i, idx] = pack.geo.sample(
                        xx[idx] + 0.5, yy[idx] + 0.5
                    ).values
                finally:
                    pack.close()
        return result.reshape(3, *x.shape)


def _sample(task):
    packs, keys, buildings, radii = task
    x, y = np.divmod(keys, SCALE)
    east, north = _rays(radii)
    X = x[:, None] + np.r_[0, east.ravel()]
    Y = y[:, None] + np.r_[0, north.ravel()]
    z = packs.read(X, Y)
    ground = z[0, :, 0]
    layers = z[:, :, 1:].reshape(3, len(x), SECTORS, len(RADII))
    block = None
    if buildings is not None:
        block = buildings.sample(X[:, 1:], Y[:, 1:]).reshape(layers.shape[1:])
    factors = exposure(ground, *layers, buildings=block, radii=radii)
    return np.where(np.isfinite(factors), np.rint(200 * factors), MISSING).astype("u1")


def build_cells(root, keys, workers=1, *, buildings=None, radius=110):
    """Build a sparse index from 1 m cells encoded as easting * 10⁶ + northing."""
    from concurrent.futures import ThreadPoolExecutor

    if not np.isfinite(radius) or not 30 <= radius <= 250:
        raise ValueError("Use a radius between 30 and 250 m")
    radii = 5 + (RADII - 5) * ((radius - 5) / 105)
    packs = _Packs(root)
    keys = np.unique(np.asarray(keys, dtype="i8"))
    if not len(keys) or np.any((keys < 0) | (keys >= 700000 * SCALE)):
        raise ValueError("Expected England BNG cells")
    x, y = np.divmod(keys, SCALE)
    tile = (x // 10000) * 100 + y // 10000
    order = np.argsort(tile, kind="stable")
    batches = [
        group[i : i + 20000]
        for group in np.split(order, np.flatnonzero(np.diff(tile[order])) + 1)
        for i in range(0, len(group), 20000)
    ]
    table = np.empty((len(keys), SECTORS), "u1")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = ((packs, keys[idx], buildings, radii) for idx in batches)
        for idx, rows in zip(batches, pool.map(_sample, tasks)):
            table[idx] = rows
    return Shelter(keys, table)


@lru_cache(maxsize=1)
def _projection():
    from pyproj.transformer import TransformerGroup

    group = TransformerGroup(4326, 27700, always_xy=True)
    if not group.best_available:
        raise ValueError("Install the OSTN15 projection grid before sampling LiDAR")
    return group.transformers[0]


def cells(lon, lat):
    """Return one BNG cell key per WGS84 sample, or -1 outside the domain."""
    x, y = _projection().transform(np.asarray(lon), np.asarray(lat))
    valid = (x >= 0) & (x < 700000) & (y >= 0) & (y < SCALE)
    return np.where(valid, np.floor(x) * SCALE + np.floor(y), -1).astype("i8")


class Shelter:
    """Sparse directional speed factors, interpolated from the upwind bearing."""

    def __init__(self, keys, table):
        if (
            keys.ndim != 1
            or not len(keys)
            or np.any(keys[1:] <= keys[:-1])
            or keys.dtype != np.dtype("i8")
            or table.dtype != np.dtype("u1")
            or table.shape != (len(keys), SECTORS)
            or np.any((table > 200) & (table != MISSING))
        ):
            raise ValueError("Invalid shelter index")
        self.keys, self.table = keys, table

    def save(self, path):
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, version=1, keys=self.keys, table=self.table)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unsupported shelter format")
            return cls(data["keys"], data["table"])

    def lookup(self, keys, bearing, *, average=False):
        """Clockwise degrees FROM grid north. Missing coverage returns NaN."""
        keys, bearing = np.broadcast_arrays(keys, bearing)
        idx = np.minimum(self.keys.searchsorted(keys), len(self.keys) - 1)
        if not np.all(np.isfinite(bearing)):
            raise ValueError("Nonfinite direction")
        if average:
            rows = self.table[idx]
            valid = rows != MISSING
            n = valid.sum(axis=-1)
            factor = np.where(valid, rows, 0).sum(axis=-1) / np.maximum(n, 1)
            ok = n == SECTORS
        else:
            sector = (bearing % 360) * (SECTORS / 360)
            j = np.floor(sector).astype(int)
            w = sector - j
            a, b = self.table[idx, j % SECTORS], self.table[idx, (j + 1) % SECTORS]
            factor = (1 - w) * a + w * b
            ok = (a != MISSING) & ((b != MISSING) | (w == 0))
        return np.where(ok & (self.keys[idx] == keys), factor / 200, np.nan)

    def factors(self, lon, lat, east, north, *, average=False):
        """Interpolate at the true upwind direction of east/north air velocity."""
        lon, lat = np.asarray(lon), np.asarray(lat)
        # Project a short true-north step to resolve grid convergence.
        x0, y0 = _projection().transform(lon, lat)
        x1, y1 = _projection().transform(lon, lat + 1e-4)
        bearing = np.degrees(np.arctan2(-east, -north) + np.arctan2(x1 - x0, y1 - y0))
        return self.lookup(
            cells(lon, lat),
            np.where(np.isfinite(bearing), bearing, 0.0),
            average=average,
        )
