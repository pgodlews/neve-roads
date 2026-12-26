"""Wind loads for scoring routes. Weather data is supplied by the caller."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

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
    shelter: Shelter | None = None
    fallback: float = 0.6
    average: bool = False

    def __post_init__(self):
        if not 0 <= self.fallback <= 1:
            raise ValueError("Expected a fraction of 10 m wind speed")

    def components(self, elapsed, lon, lat, ex, ny, flags):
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
        if self.shelter is not None:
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
