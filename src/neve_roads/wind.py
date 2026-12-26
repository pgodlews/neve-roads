"""Wind loads for scoring routes. Weather data is supplied by the caller."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .road_wind import RoadShelter
from .shelter import Shelter, build_cells, cells
from .source import BRIDGE, COVERED, TUNNEL


def samples(route, d, mid):
    """WGS84 positions and unit east/north road tangents for the scoring grid."""
    coords = np.asarray(route["geometry"]["coordinates"], dtype=float)
    if coords.shape != (len(d) + 1, 2) or not np.isfinite(coords).all():
        raise ValueError("Expected full route geometry")
    lengths = d[d > 0]
    ends = lengths.cumsum()
    idx = np.minimum(ends.searchsorted(mid), len(ends) - 1)
    f = 1 - (ends[idx] - mid) / lengths[idx]
    vectors = np.diff(coords, axis=0)[d > 0][idx]
    lon, lat = (coords[:-1][d > 0][idx] + f[:, None] * vectors).T
    east, north = vectors.T
    east = east * np.cos(np.radians(lat))
    norm = np.hypot(east, north)
    if np.any(norm == 0):
        raise ValueError("Zero heading on a positive-distance span")
    return lon, lat, east / norm, north / norm


def build_routes(root, routes, workers=1):
    """Build only the LiDAR cells needed by the supplied annotated routes."""
    keys = []
    for route in routes:
        d = np.concatenate(
            [leg["annotation"]["distance"] for leg in route["legs"]]
        ).astype(float)
        total = d.sum()
        if not np.all(np.isfinite(d) & (d >= 0)) or total <= 0:
            raise ValueError("Invalid distances")
        grid = np.linspace(0, total, 1 + int(np.ceil(total / 5)))
        lon, lat, _, _ = samples(route, d, (grid[1:] + grid[:-1]) / 2)
        keys.append(cells(lon, lat))
    if not keys:
        raise ValueError("No routes")
    keys = np.concatenate(keys)
    return build_cells(root, keys[keys >= 0], workers)


@dataclass(frozen=True)
class Wind:
    """10 m air velocity (east, north in m/s) or provider(elapsed_s, lon, lat)."""

    velocity: tuple[float, float] | Callable
    shelter: Shelter | RoadShelter | None = None
    fallback: float = 0.6
    average: bool = False

    def __post_init__(self):
        if not 0 <= self.fallback <= 1:
            raise ValueError("Expected a fraction of 10 m wind speed")

    @classmethod
    def from_bearing(cls, speed, direction, **kwargs):
        """Meteorological direction FROM true north (degrees), speed in m/s."""
        if (
            not np.all(np.isfinite([speed, direction]))
            or speed < 0
            or not 0 <= direction <= 360
        ):
            raise ValueError("Invalid wind speed or bearing")
        theta = np.radians(direction)
        return cls((-speed * np.sin(theta), -speed * np.cos(theta)), **kwargs)

    def components(self, elapsed, lon, lat, ex, ny, flags, *, spans=None):
        """Return headwind, signed crosswind and supported shelter mask."""
        data = (
            self.velocity(elapsed, lon, lat)
            if callable(self.velocity)
            else self.velocity
        )
        u, w = (np.broadcast_to(np.asarray(x, float), np.shape(lon)) for x in data)
        if not np.all(np.isfinite(u) & np.isfinite(w)):
            raise ValueError("Nonfinite wind")
        fraction = np.full(np.shape(lon), np.nan)
        if isinstance(self.shelter, RoadShelter):
            if spans is None:
                raise ValueError("Road shelter requires span indices")
            fraction = self.shelter.factors_for_spans(spans, u, w, average=self.average)
        elif self.shelter is not None:
            fraction = self.shelter.factors(lon, lat, u, w, average=self.average)
        # A terrain model under a bridge does not give the deck height.
        covered = (flags & (TUNNEL | COVERED)) != 0
        supported = np.isfinite(fraction) & ~covered & ((flags & BRIDGE) == 0)
        factor = np.where(covered, 0.0, np.where(supported, fraction, self.fallback))
        return -(ex * u + ny * w) * factor, (ex * w - ny * u) * factor, supported


def drag_term(speed, head, cross):
    """Along-road projection of quadratic air drag divided by ½ρCdA."""
    along = speed + head
    return along * np.hypot(along, cross)


def road_components(graph, wind):
    """Project a steady wind onto forward headings. Reverse negates both terms."""
    if callable(wind.velocity) or isinstance(wind.shelter, Shelter):
        raise TypeError("Search needs steady wind and optional RoadShelter")
    if wind.shelter is not None and wind.shelter.graph is not graph:
        raise ValueError("Road shelter belongs to another graph")
    u, v = map(float, wind.velocity)
    if not np.isfinite([u, v]).all():
        raise ValueError("Nonfinite wind")
    head = np.empty(len(graph.src), "f4")
    cross = np.empty_like(head)
    for i in range(0, len(head), 500000):
        sl = slice(i, i + 500000)
        a, b = graph.coords[graph.src[sl]] * 1e-6, graph.coords[graph.dst[sl]] * 1e-6
        dx, dy = (b - a).T
        dx *= np.cos(np.radians((a[:, 1] + b[:, 1]) / 2))
        norm = np.maximum(np.hypot(dx, dy), 1.0e-12)
        scale = np.full(len(dx), wind.fallback, dtype=float)
        if wind.shelter is not None:
            keys = wind.shelter.index.keys
            lo, hi = keys.searchsorted([i, i + len(dx)])
            ids = keys[lo:hi]
            f = wind.shelter.factors_for_spans(ids, u, v, average=wind.average)
            scale[ids - i] = np.where(np.isfinite(f), f, wind.fallback)
        flags = graph.flags[sl]
        scale[flags & BRIDGE != 0] = wind.fallback
        scale[flags & (TUNNEL | COVERED) != 0] = 0
        head[sl] = -(dx * u + dy * v) * scale / norm
        cross[sl] = (dx * v - dy * u) * scale / norm
    return head, cross
