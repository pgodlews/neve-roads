"""Rescore complete routes on a common distance grid."""

from dataclasses import dataclass

import numpy as np

from .routing import Vehicle
from .source import FERRY

DEFAULT_VEHICLE = Vehicle()


@dataclass(frozen=True)
class Estimate:
    kwh: float
    seconds: float
    coverage: float
    ascent_m: float
    descent_m: float
    distance_m: float
    ferry_m: float
    extreme_m: float
    shelter_coverage: float | None = None

    @property
    def net_m(self):
        return self.ascent_m - self.descent_m


def _motion(distance, duration, grid):
    # Approximate target speeds from annotations excluding turn delays.
    target = np.divide(
        distance, duration, out=np.full_like(distance, 10.0), where=duration > 0
    )
    v = np.clip(target, 2.8, 31.3)[
        np.minimum(distance.cumsum().searchsorted(grid), len(target) - 1)
    ]
    v = np.convolve(np.pad(v, 6, mode="edge"), np.ones(13) / 13, mode="valid")
    v[0] = v[-1] = 0
    # Forward and reverse envelopes bound acceleration and braking.
    u = np.minimum.accumulate(v**2 - 2.6 * grid) + 2.6 * grid
    u = np.maximum(0, np.minimum.accumulate((u + 3.2 * grid)[::-1])[::-1] - 3.2 * grid)
    return np.maximum(1, (np.sqrt(u[:-1]) + np.sqrt(u[1:])) / 2), np.diff(u)


def estimate(graph, route, vehicle=DEFAULT_VEHICLE, *, wind=None):
    """Moving-speed estimate. Unsupported elevations contribute zero slope."""
    eta = float(route["duration"])
    annotations = [leg["annotation"] for leg in route["legs"]]
    d = np.concatenate([a["distance"] for a in annotations]).astype(float)
    tm = np.concatenate([a["duration"] for a in annotations]).astype(float)
    if (
        d.shape != tm.shape
        or not np.isfinite(eta)
        or eta < 0
        or not np.isfinite(tm).all()
        or np.any(tm < 0)
        or not np.any(d > 0)
    ):
        raise ValueError("Invalid distance or duration annotations")
    p = graph.route(route)
    total = p.distance_m[-1]
    grid = np.linspace(0, total, 1 + int(np.ceil(total / 5)))
    dx = np.diff(grid)
    dh = np.zeros_like(dx)
    known = gain = loss = 0.0
    for x, z in p.sections(30):
        known += x[-1] - x[0]
        gain += np.maximum(np.diff(z), 0).sum()
        loss += np.maximum(-np.diff(z), 0).sum()
        j = max(0, grid.searchsorted(x[0], side="right") - 1)
        k = min(len(dx), grid.searchsorted(x[-1]))
        dh[j:k] += np.diff(np.interp(grid[j : k + 1], x, z))
    v, dv2 = _motion(d[d > 0], tm[d > 0], grid)
    aero = v**2
    coverage = None
    if wind is not None:
        from .wind import drag_term, samples

        mid = (grid[1:] + grid[:-1]) / 2
        position = samples(route, d, mid)
        dt = dx / v
        elapsed = (dt.cumsum() - 0.5 * dt) * eta / dt.sum()
        flags = p.flags[p.distance_m[1:].searchsorted(mid)]
        from .road_wind import RoadShelter

        spans = None
        if isinstance(wind.shelter, RoadShelter):
            if wind.shelter.graph is not graph:
                raise ValueError("Road shelter belongs to another graph")
            ids = np.concatenate([graph.locate(a["nodes"])[0] for a in annotations])
            ii = np.minimum(d[d > 0].cumsum().searchsorted(mid), np.sum(d > 0) - 1)
            spans = ids[d > 0][ii]
        head, cross, known_wind = wind.components(
            elapsed, *position, flags, spans=spans
        )
        aero = drag_term(v, head, cross)
        coverage = float(dx[known_wind].sum() / total)
    work = (
        vehicle.mass_kg * 9.80665 * (vehicle.rolling * dx + dh)
        + 0.6125 * vehicle.drag_area_m2 * aero * dx
        + 0.5 * vehicle.mass_kg * dv2
    )
    joules = np.where(
        work >= 0,
        work / vehicle.efficiency,
        np.maximum(work * vehicle.regen, -1000 * vehicle.regen_kw * dx / v),
    )
    kwh = joules.sum() / 3.6e6 + vehicle.aux_kw * eta / 3600
    ferry = np.diff(p.distance_m)[(p.flags & FERRY) != 0].sum()
    extreme = dx[np.abs(dh / dx) > 0.30].sum()
    return Estimate(
        float(kwh),
        eta,
        float(known / total),
        float(gain),
        float(loss),
        float(total),
        float(ferry),
        float(extreme),
        coverage,
    )


def rank(
    graph,
    routes,
    vehicle=DEFAULT_VEHICLE,
    *,
    max_seconds=np.inf,
    min_coverage=0.9,
    wind=None,
):
    """Yield (comparable kWh, estimate, route) for routes with shared endpoints.

    Reference net height is taken from the first eligible route. Correct
    spurious net potential differences across short terrain gaps.
    """
    if np.isnan(max_seconds) or max_seconds < 0 or not 0 <= min_coverage <= 1:
        raise ValueError("Invalid time budget or coverage")
    ref = endpoints = None
    ranked = []
    for route in routes:
        if route["duration"] > max_seconds:
            continue
        e = estimate(graph, route, vehicle, wind=wind)
        if (
            e.coverage < min_coverage
            or e.ferry_m >= 1
            or e.extreme_m >= 0.01 * e.distance_m
        ):
            continue
        ends = np.array(route["geometry"]["coordinates"])[[0, -1]]
        if ref is None:
            ref, endpoints = e.net_m, ends
        if not np.allclose(endpoints, ends, atol=2e-6, rtol=0):
            raise ValueError("Routes must share endpoints")
        if abs(ref - e.net_m) >= 15:
            continue
        correction = (
            (ref - e.net_m)
            * vehicle.mass_kg
            * 9.80665
            * (0.5 / vehicle.efficiency + 0.5 * vehicle.regen)
            / 3.6e6
        )
        ranked.append((float(e.kwh + correction), e, route))
    yield from sorted(ranked, key=lambda row: row[0])
