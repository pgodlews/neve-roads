"""Look up OSM node pairs, directed OSRM states and annotated routes offline."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .codec import Profiles
from .source import FERRY, FORD, GAP, STEEP, STRUCTURE
from .topology import keys


def runs(good):
    bounds = np.flatnonzero(np.diff(np.r_[False, good, False]))
    return bounds.reshape(-1, 2)


@dataclass(frozen=True)
class Profile:
    distance_m: np.ndarray
    elevation_m: np.ndarray
    flags: np.ndarray  # per interval

    def sections(self, window_m=30):
        """Continuous trusted sections, resampled and smoothed in distance space."""
        if window_m < 0 or not np.isfinite(window_m):
            raise ValueError("Invalid smoothing distance")
        s, z = self.distance_m, self.elevation_m
        ok = (
            np.isfinite(z[:-1])
            & np.isfinite(z[1:])
            & ((self.flags & (STRUCTURE | FERRY | STEEP | FORD | GAP)) == 0)
        )
        for i, j in runs(ok):
            x, h = s[i : j + 1], z[i : j + 1]
            if window_m == 0:
                yield x, h
                continue
            # Keep exact endpoints and avoid summing one-cell variations as hills.
            n = max(1, int(np.ceil((x[-1] - x[0]) / 5)))
            grid = np.linspace(x[0], x[-1], n + 1)
            raw = np.interp(grid, x, h)
            width = min(n // 2, round(window_m / 10))
            if width:
                smoothed = np.convolve(
                    np.pad(raw, width, mode="edge"),
                    np.full(2 * width + 1, 1 / (2 * width + 1)),
                    mode="valid",
                )
                smoothed[0], smoothed[-1] = raw[0], raw[-1]
                raw = smoothed
            yield grid, raw

    def grades(self, window_m=30):
        """Yield interval midpoints in metres and signed grades in percent per section."""
        for s, z in self.sections(window_m):
            ds = np.diff(s)
            positive = ds > 0
            yield (
                (s[:-1] + s[1:])[positive] / 2,
                100 * np.diff(z)[positive] / ds[positive],
            )

    def summary(self, window_m=30):
        gain = loss = known = 0.0
        for s, z in self.sections(window_m):
            dh = np.diff(z)
            gain += np.maximum(0, dh).sum()
            loss += np.maximum(0, -dh).sum()
            known += s[-1] - s[0]
        total = float(self.distance_m[-1])
        return {
            "distance_m": total,
            "ascent_m": float(gain),
            "descent_m": float(loss),
            "coverage": float(known / total) if total else 0.0,
            "unknown_m": max(0.0, float(total - known)),
        }

    def energy(
        self,
        *,
        speed_kmh,
        mass_kg=2000.0,
        drag_area_m2=0.58,
        rolling=0.01,
        efficiency=0.9,
        regen=0.65,
        regen_kw=50.0,
        aux_kw=0.6,
        window_m=30,
    ):
        """Constant-speed scenario. Unknown grade intervals contribute no energy or distance."""
        params = (
            speed_kmh,
            mass_kg,
            drag_area_m2,
            rolling,
            efficiency,
            regen,
            regen_kw,
            aux_kw,
        )
        if (
            not np.all(np.isfinite(params))
            or min(params) < 0
            or min(speed_kmh, mass_kg, efficiency) <= 0
            or max(efficiency, regen) > 1
        ):
            raise ValueError("Invalid vehicle or speed")
        v = speed_kmh / 3.6
        weight = mass_kg * 9.80665
        drag = 0.5 * 1.225 * drag_area_m2 * v * v
        battery = flat = distance = 0.0
        for s, z in self.sections(window_m):
            dx, dh = np.diff(s), np.diff(z)
            ds = np.hypot(dx, dh)
            dt = ds / v
            work = weight * (rolling * dx + dh) + drag * ds
            battery += (
                np.where(
                    work >= 0,
                    work / efficiency,
                    np.maximum(work * regen, -regen_kw * 1000 * dt),
                )
                + aux_kw * 1000 * dt
            ).sum()
            distance += dx.sum()
            flat += (
                (weight * rolling + drag) / efficiency + aux_kw * 1000 / v
            ) * dx.sum()
        return {
            "modelled_m": float(distance),
            "battery_kwh": float(battery / 3.6e6) if distance else None,
            "flat_kwh": float(flat / 3.6e6) if distance else None,
            "terrain_delta_kwh": float((battery - flat) / 3.6e6) if distance else None,
        }


class Graph:
    def __init__(self, folder):
        folder = Path(folder)
        if folder.is_file():
            from .tiles import attach

            attach(self, folder)
            return
        self.metadata = json.loads((folder / "manifest.json").read_text())
        if self.metadata["format"] != 1:
            raise ValueError("Unsupported graph version")
        for name in (
            "ids",
            "coords",
            "src",
            "dst",
            "length",
            "flags",
            "directions",
            "key",
            "order",
            "geometry",
            "geometry_offsets",
            "state_ids",
            "state_geometry",
            "turn_offsets",
            "successors",
            "offsets",
        ):
            setattr(self, name, np.load(folder / f"{name}.npy", mmap_mode="r"))
        self.profiles = Profiles(
            folder, self.metadata["codec"], self.metadata.get("error_m", 0.02)
        )

    def close(self):
        self.profiles.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def turns(self, state):
        """Return local state IDs that can follow this local directed state."""
        if not 0 <= state < len(self.state_ids):
            raise IndexError(state)
        a, b = self.turn_offsets[state : state + 2]
        return self.successors[a:b]

    def state_spans(self, state):
        if not 0 <= state < len(self.state_ids):
            raise IndexError(state)
        bits = int(self.state_geometry[state])
        gid = bits & 0x7FFFFFFF
        start, end = map(int, self.geometry_offsets[gid : gid + 2])
        forward = bool(bits >> 31)
        for i in range(start, end) if forward else range(end - 1, start - 1, -1):
            a, b = int(self.ids[self.src[i]]), int(self.ids[self.dst[i]])
            yield (a, b) if forward else (b, a)

    def locate(self, nodes):
        osm = np.asarray(nodes, dtype=np.uint64)
        if osm.ndim != 1 or len(osm) < 2:
            raise ValueError("At least two node IDs are required")
        p = np.searchsorted(self.ids, osm)
        valid = p < len(self.ids)
        valid[valid] &= self.ids[p[valid]] == osm[valid]
        # All comparisons must remain unsigned. Mixed 64-bit keys lose precision.
        k = keys(p[:-1].astype("u4"), p[1:].astype("u4"))
        j = np.searchsorted(self.key, k)
        ok = valid[:-1] & valid[1:] & (j < len(self.key))
        ok[ok] &= self.key[j[ok]] == k[ok]
        idx = self.order[np.minimum(j, len(self.order) - 1)]
        forward = self.src[idx] == p[:-1]
        ok &= (self.directions[idx] & np.where(forward, 1, 2)) != 0
        return np.where(ok, idx.astype("i8"), -1), forward

    def edge(self, u, v):
        """Raw ground samples, oriented in the requested legal direction."""
        ids, direction = self.locate([u, v])
        if ids[0] < 0:
            raise KeyError((u, v))
        return self._edge(ids[0], direction[0])

    def _edge(self, i, forward):
        a, b = self.offsets[i : i + 2]
        h = self.profiles.read(int(a), int(b))
        if not forward:
            h = h[::-1]
        return Profile(
            np.linspace(0, self.length[i], len(h), dtype=float),
            h,
            np.full(len(h) - 1, self.flags[i], "u1"),
        )

    def _fraction(self, i, forward, point):
        a, b = self.coords[[self.src[i], self.dst[i]]] * 1e-6
        if not forward:
            a, b = b, a
        scale = [np.cos(np.radians(a[1])), 1.0]
        vector = (b - a) * scale
        offset = (point - a) * scale
        fraction = float(
            np.clip(np.dot(offset, vector) / max(np.dot(vector, vector), 1e-20), 0, 1)
        )
        if np.linalg.norm(offset - fraction * vector) * 111320 > 1.0:
            return np.nan
        return fraction

    def route(self, route):
        """Join a full OSRM GeoJSON route. Keep unmatched spans as explicit gaps."""
        coords = np.asarray(route["geometry"]["coordinates"], dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or not np.all(np.isfinite(coords)):
            raise ValueError("Expected full GeoJSON geometry")
        pos = 0
        chunks = []
        for leg in route["legs"]:
            ann = leg["annotation"]
            nodes = ann["nodes"]
            lengths = np.asarray(ann["distance"], dtype=float)
            if (
                len(lengths) != len(nodes) - 1
                or pos + len(nodes) > len(coords)
                or not np.all(np.isfinite(lengths) & (lengths >= 0))
            ):
                raise ValueError("Need aligned OSRM nodes, distances and full geometry")
            indices, dirs = self.locate(nodes)
            # Interior vertices must agree with this OSM snapshot. Only the two
            # leg endpoints may be snapped to a point between graph nodes.
            if len(nodes) > 2:
                p = np.searchsorted(self.ids, np.asarray(nodes[1:-1], dtype="u8"))
                p = np.minimum(p, len(self.ids) - 1)
                matches = self.ids[p] == np.asarray(nodes[1:-1], dtype="u8")
                moved = np.any(
                    np.abs(
                        self.coords[p] - coords[pos + 1 : pos + len(nodes) - 1] * 1e6
                    )
                    > 1.01,
                    axis=1,
                )
                stale = matches & moved
                indices[:-1][stale] = -1
                indices[1:][stale] = -1
            for k, (i, fwd, d) in enumerate(zip(indices, dirs, lengths)):
                if d <= 0:
                    continue
                if i < 0 or self.length[i] <= 0:
                    chunks.append(
                        (
                            np.array([d]),
                            np.array([np.nan, np.nan]),
                            np.array([GAP], "u1"),
                        )
                    )
                    continue
                edge = self._edge(i, fwd)
                x, h = edge.distance_m, edge.elevation_m
                start = (
                    self._fraction(i, fwd, coords[pos + k]) * x[-1] if k == 0 else 0.0
                )
                end = (
                    self._fraction(i, fwd, coords[pos + k + 1]) * x[-1]
                    if k == len(lengths) - 1
                    else x[-1]
                )
                if (
                    not np.isfinite(start + end)
                    or end <= start
                    or abs(end - start - d) > max(1.0, 0.04 * d)
                ):
                    chunks.append(
                        (
                            np.array([d]),
                            np.array([np.nan, np.nan]),
                            np.array([GAP], "u1"),
                        )
                    )
                    continue
                points = np.r_[start, x[(x > start) & (x < end)], end]
                z = np.interp(points, x, h)
                flags = int(self.flags[i])
                if flags & (STRUCTURE | FERRY | STEEP | FORD | GAP):
                    z[:] = np.nan
                chunks.append(
                    (
                        np.diff(points) * (d / (end - start)),
                        z,
                        np.full(len(z) - 1, flags, "u1"),
                    )
                )
            pos += len(lengths)
        if pos + 1 != len(coords) or not chunks:
            raise ValueError("Expected a non-empty full GeoJSON route")
        ds = np.concatenate([c[0] for c in chunks])
        z = np.full(len(ds) + 1, np.nan)
        offset = 0
        for steps, h, flags in chunks:
            if np.isfinite(h[0]):
                z[offset] = h[0]
            z[offset + 1 : offset + len(h)] = h[1:]
            offset += len(steps)
        flags = np.concatenate([c[2] for c in chunks])
        return Profile(np.r_[0, np.cumsum(ds)], z, flags)
