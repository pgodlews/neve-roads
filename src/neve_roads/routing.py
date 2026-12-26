"""Experimental energy-weighted search over the directed Névé turn graph."""

import heapq
from dataclasses import dataclass

import numpy as np

from .codec import BLOCK
from .source import FERRY, FORD, GAP, STEEP, STRUCTURE

MASK = 0x7FFFFFFF


@dataclass(frozen=True)
class Vehicle:
    mass_kg: float = 1850
    rolling: float = 0.010
    drag_area_m2: float = 0.51
    efficiency: float = 0.90
    regen: float = 0.65
    regen_kw: float = 50
    aux_kw: float = 1.2

    def __post_init__(self):
        a = list(vars(self).values())
        if (
            not np.isfinite(a).all()
            or min(a) < 0
            or not self.mass_kg
            or not 0 < self.efficiency <= 1
            or self.regen > 1
        ):
            raise ValueError("Invalid vehicle")

    def cost(self, distance, rise, seconds, air=None):
        """Non-negative Wh proxy, removing a common potential energy term."""
        speed = np.clip(distance / np.maximum(seconds, 0.01), 2.8, 31.3)
        aero = speed**2
        if air is not None:
            from .wind import drag_term

            # Keep the potential-reweighted Dijkstra proxy nonnegative
            # even if a strong tailwind overtakes the car.
            aero = np.maximum(0, drag_term(speed, *air))
        gravity = self.mass_kg * 9.80665 * rise
        work = gravity + distance * (
            self.mass_kg * 9.80665 * self.rolling + 0.6125 * self.drag_area_m2 * aero
        )
        battery = np.where(
            work >= 0,
            work / self.efficiency,
            np.maximum(work * self.regen, -1000 * self.regen_kw * seconds),
        )
        residual = battery - gravity * (0.5 / self.efficiency + 0.5 * self.regen)
        return np.maximum(residual, 0) / 3600 + self.aux_kw * seconds / 3.6


def _rises(graph):
    # Decode each block just once. The search uses endpoint slopes, the
    # final evaluation can use the full smoothed profile via Graph.route.
    h = np.empty(int(graph.offsets[-1]), "f4")
    for a in range(0, len(h), BLOCK):
        h[a : a + BLOCK] = graph.profiles.read(a, min(len(h), a + BLOCK))
    dh = h[graph.offsets[1:] - 1] - h[graph.offsets[:-1]]
    dh[
        (graph.flags & (STRUCTURE | STEEP | GAP | FORD | FERRY) != 0) | ~np.isfinite(dh)
    ] = 0
    return dh


def _weights(g, times, vehicle, terrain, wind):
    air = None
    if wind is not None:
        from .wind import road_components

        air = road_components(g, wind)
    bits = g.state_geometry
    n = len(bits)
    wh = np.empty(n, "f4")
    eta = np.empty(n, "f4")
    rise = _rises(g) if terrain else 0.0
    banned = (g.flags & (FERRY | FORD)) != 0
    for row in (0, 1):
        keep = (bits >> 31) == 1 - row
        gid = bits[keep] & MASK
        sec = times.seconds[row]
        wait = times.delay[row]
        if row and air is not None:
            air = (-air[0], -air[1])
        cost = (
            vehicle.cost(g.length, rise if row == 0 else -rise, sec, air)
            + vehicle.aux_kw * wait / 3.6
        )
        cost[banned] = np.inf
        wh[keep] = np.bincount(g.geometry, weights=cost)[gid]
        eta[keep] = np.bincount(g.geometry, weights=sec + wait)[gid]
    return wh, eta


def _search(
    offsets,
    successors,
    turns,
    wh,
    seconds,
    starts,
    remaining,
    goals,
    prefix,
    extra,
    aux,
    dist,
    prev,
):
    # Labels are costs at the END of a state. Finish on arrival at a
    # target state, before dominance pruning, so a one-way loop back to
    # an earlier point of the source state is possible.
    queue = [(np.inf, -1)]
    touched = [-1]
    best = np.inf
    last = -1
    goal = -1
    for i in range(len(starts)):
        s = int(starts[i])
        if not np.isfinite(wh[s]):
            continue
        cost = wh[s] + extra * seconds[s]
        for j in range(len(goals)):
            if s == goals[j] and prefix[j] + remaining[i] >= 1.0:
                direct = cost * (prefix[j] + remaining[i] - 1.0)
                if direct < best:
                    best, goal = direct, s
        dist[s] = remaining[i] * cost
        prev[s] = -1
        touched.append(s)
        heapq.heappush(queue, (dist[s], s))
    while queue:
        label, u = heapq.heappop(queue)
        if label >= best:
            break
        if label > dist[u]:
            continue
        for e in range(offsets[u], offsets[u + 1]):
            v = np.int64(successors[e])
            if not np.isfinite(wh[v]) or not np.isfinite(turns[e]):
                continue
            entry = label + (extra + aux) * turns[e]
            cost = wh[v] + extra * seconds[v]
            for j in range(len(goals)):
                if v == goals[j] and entry + prefix[j] * cost < best:
                    best = entry + prefix[j] * cost
                    last, goal = u, v
            candidate = entry + cost
            if candidate < dist[v]:
                if not np.isfinite(dist[v]):
                    touched.append(v)
                dist[v] = candidate
                prev[v] = u
                heapq.heappush(queue, (candidate, v))
    for i in range(1, len(touched)):
        dist[touched[i]] = np.inf
    path = [goal]
    while last >= 0:
        path.append(last)
        last = np.int64(prev[last])
    return path[::-1]


def _distances(coords):
    """WGS84 local scale at the midpoint of each 0.05° latitude band."""
    lon, lat = np.rint(coords.T * 1e6).astype("i8")
    mid = np.abs(lat[1:] + lat[:-1]) // 2
    phi = np.radians((np.maximum(mid - 1, 0) // 50000 + 0.5) * 0.05)
    e2 = 0.0066943799901413165
    k = 1 / (1 - e2 * np.sin(phi) ** 2)
    unit = np.pi / 180 * 6378137e-6 * np.sqrt(k)
    return unit * np.hypot(np.diff(lon) * np.cos(phi), np.diff(lat) * (1 - e2) * k)


@dataclass(frozen=True)
class Snap:
    """Point on a stored span, fraction measured from graph.src."""

    span: int
    fraction: float

    @classmethod
    def from_pair(cls, g, u, v, point):
        spans, _ = g.locate([u, v])
        i = int(spans[0])
        if i < 0:
            raise KeyError((u, v))
        f = g._fraction(i, True, np.asarray(point))
        if not np.isfinite(f):
            raise ValueError("Point off road span")
        return cls(i, f)


class Router:
    """Reusable per-worker workspace. Optionally JIT the same search with Numba."""

    def __init__(
        self, graph, timings, vehicle=Vehicle(), *, terrain=True, jit=False, wind=None
    ):
        self.g, self.t, self.vehicle = graph, timings, vehicle
        if (
            timings.seconds.shape != (2, len(graph.src))
            or timings.delay.shape != timings.seconds.shape
            or timings.turns.shape != graph.successors.shape
        ):
            raise ValueError("Timings and graph must align")
        for a in (timings.seconds, timings.delay, timings.turns):
            if (
                np.any(a < 0)
                or np.any(np.isnan(a))
                or (a is not timings.turns and not np.all(np.isfinite(a)))
            ):
                raise ValueError("Invalid timings")
        self.wh, self.seconds = _weights(graph, timings, vehicle, terrain, wind)
        self.wind, self.terrain = wind, terrain
        self._calm = None
        self.order = np.argsort(graph.state_geometry, kind="stable")
        self.keys = graph.state_geometry[self.order]
        self.dist = np.full(len(self.keys), np.inf)
        self.prev = np.empty(len(self.keys), "i8")
        self.search = _search
        if jit:
            from numba import njit

            self.search = njit(cache=True, boundscheck=True)(_search)

    def _ends(self, snap, origin):
        g = self.g
        i = snap.span
        if not 0 <= i < len(g.src) or not 0 <= snap.fraction <= 1:
            raise ValueError("Invalid snap")
        gid = int(g.geometry[i])
        a, b = g.geometry_offsets[gid : gid + 2]
        length = g.length[a:b].sum(dtype=float)
        if length <= 0:
            raise ValueError("Zero-length geometry")
        fraction = (
            g.length[a:i].sum(dtype=float) + snap.fraction * float(g.length[i])
        ) / length
        states, parts = [], []
        for forward in (0, 1):
            key = gid | (forward << 31)
            lo = self.keys.searchsorted(np.uint32(key))
            hi = self.keys.searchsorted(np.uint32(key), side="right")
            # Only the canonical state may start a route. Duplicates
            # encode via-way history and can be reached through turns.
            for s in self.order[lo : min(lo + 1, hi) if origin else hi]:
                states.append(s)
                parts.append(1 - fraction if forward == origin else fraction)
        return np.asarray(states, "i8"), np.asarray(parts, float)

    def _paths(
        self,
        weights,
        start,
        end,
        *,
        penalties=(0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 1000.0),
    ):
        """Yield distinct state sequences for extra time prices in Wh/s."""
        origins = self._ends(start, True)
        goals = self._ends(end, False)
        if not origins[0].size or not goals[0].size:
            return
        seen = set()
        for price in penalties:
            if not np.isfinite(price) or price < 0:
                raise ValueError("Invalid time price")
            path = tuple(
                self.search(
                    self.g.turn_offsets,
                    self.g.successors,
                    self.t.turns,
                    weights,
                    self.seconds,
                    *origins,
                    *goals,
                    float(price),
                    self.vehicle.aux_kw / 3.6,
                    self.dist,
                    self.prev,
                )
            )
            # All finite prices use the same accessible turns. Avoid a
            # second full traversal if the target is unreachable.
            if path[0] < 0:
                return
            if path not in seen:
                seen.add(path)
                yield path

    def paths(self, start, end, *, include_calm=False, **kwargs):
        """Search wind weights first, optionally retaining calm alternatives."""
        seen = set()
        if "penalties" in kwargs:
            kwargs["penalties"] = tuple(kwargs["penalties"])
        for path in self._paths(self.wh, start, end, **kwargs):
            seen.add(path)
            yield path
        if include_calm and self.wind is not None:
            if self._calm is None:
                self._calm = _weights(self.g, self.t, self.vehicle, self.terrain, None)[
                    0
                ]
            for path in self._paths(self._calm, start, end, **kwargs):
                if path not in seen:
                    yield path

    def candidates(self, start, end, **kwargs):
        for path in self.paths(start, end, **kwargs):
            yield self._route(start, end, path)

    def _route(self, start, end, path):
        g = self.g
        spans, rows, turns = [], [], 0.0
        for j, s in enumerate(path):
            bits = int(g.state_geometry[s])
            row = 1 - (bits >> 31)
            a, b = map(int, g.geometry_offsets[bits & MASK : (bits & MASK) + 2])
            indices = list(range(b - 1, a - 1, -1) if row else range(a, b))
            if j == 0:
                indices = indices[indices.index(start.span) :]
            else:
                prev = path[j - 1]
                pos = np.flatnonzero(g.turns(prev) == s)
                turns += float(self.t.turns[int(g.turn_offsets[prev]) + pos].min())
            if j == len(path) - 1:
                indices = indices[: indices.index(end.span) + 1]
            spans.extend(indices)
            rows.extend([row] * len(indices))
        i, r = np.array(spans), np.array(rows)
        u, v = np.where(r, g.dst[i], g.src[i]), np.where(r, g.src[i], g.dst[i])
        if np.any(v[:-1] != u[1:]):
            raise ValueError("Disconnected route")
        nodes = np.r_[u, v[-1]]
        coords = g.coords[nodes] * 1e-6
        for j, snap in ((0, start), (-1, end)):
            a, b = g.coords[[g.src[snap.span], g.dst[snap.span]]] * 1e-6
            coords[j] = np.round(a + (b - a) * snap.fraction, 6)
        d = _distances(coords)
        seconds = self.t.seconds[r, i].astype(float)
        # Fractional endpoints only affect moving time. Keep vertex
        # delays separate, like turn delays in the OSRM annotations.
        first = start.fraction if not r[0] else 1 - start.fraction
        last = end.fraction if not r[-1] else 1 - end.fraction
        if len(i) == 1:
            seconds[0] *= max(0.0, last - first)
        else:
            seconds[0] *= 1 - first
            seconds[-1] *= last
        seconds = seconds.round(1)
        eta = seconds.sum() + self.t.delay[r[:-1], i[:-1]].sum(dtype=float) + turns
        ann = {
            "nodes": g.ids[nodes].tolist(),
            "distance": d.tolist(),
            "duration": seconds.tolist(),
        }
        return {
            "geometry": {"type": "LineString", "coordinates": coords.tolist()},
            "legs": [{"annotation": ann}],
            "duration": round(float(eta), 1),
            "distance": float(d.sum()),
        }
