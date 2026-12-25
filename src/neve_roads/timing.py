"""Static car timings for v1 graph directories built with OSRM 26.4.1."""

import hashlib
from dataclasses import dataclass

import numpy as np

from .topology import member


def duration_at(words, positions):
    """22-bit unsigned deciseconds. The last word may have no successor."""
    p = positions.astype("u8") * 22
    j, shift = p >> 6, p & 63
    hi = words[np.minimum(j + 1, len(words) - 1)]
    return (((words[j] >> shift) | (hi << (64 - shift))) & 0x3FFFFF).astype("i4")


@dataclass(frozen=True)
class Timings:
    # Rows 0 and 1 are forward and reverse in stored geometry order.
    seconds: np.ndarray
    delay: np.ndarray  # delay after a span, before the next span
    turns: np.ndarray  # CSR order, infinity disables a transition

    @classmethod
    def from_osrm(cls, graph, base):
        hashes = graph.metadata.get("osrm_sha256", {})
        for suffix in ("geometry", "ebg", "ebg_nodes"):
            with open(f"{base}.{suffix}", "rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes.get(
                    suffix
                ):
                    raise ValueError(f"OSRM snapshot mismatch: {suffix}")
        index = member(base, "geometry", "segment_data/index")
        nodes = member(base, "geometry", "segment_data/nodes")
        if len(index) != len(graph.geometry_offsets):
            raise ValueError("Expected a complete v1 graph directory")
        # OSRM stores pairs with repeated interior vertices. A repeated
        # vertex may carry a nonzero traffic light or barrier delay.
        gid = graph.geometry
        positions = index[gid] + 2 * (np.arange(len(gid)) - graph.geometry_offsets[gid])
        full = np.diff(index) == 2 * np.diff(graph.geometry_offsets)
        if not full[graph.state_geometry & 0x7FFFFFFF].all():
            raise ValueError("Unsupported segment layout")
        live = full[gid]
        positions[~live] = 0  # truncated border geometries have no routing states
        if np.any(nodes[positions[live]] == nodes[positions[live] + 1]):
            raise ValueError("Unexpected repeated node")
        seconds = np.zeros((2, len(gid)), "f4")
        delay = np.zeros_like(seconds)
        for row, name in enumerate(("forward", "reverse")):
            packed = member(
                base, "geometry", f"segment_data/{name}_durations/packed", "<u8"
            )
            p = positions + (1 - row)
            seconds[row] = duration_at(packed, p) / 10
            inside = (
                np.r_[gid[1:] == gid[:-1], False]
                if not row
                else np.r_[False, gid[1:] == gid[:-1]]
            )
            inside &= live
            wait = duration_at(packed, p[inside] + (1 if not row else -1))
            delay[row, inside] = wait / 10
        turns = _turns(graph, base, seconds, delay)
        return cls(seconds, delay, turns)


def _turns(graph, base, seconds, delay):
    edges = member(base, "ebg", "edge_based_edge_list", width=6)
    weight = member(base, "turn_weight_penalties", "turn_penalty/weight", "<i2")
    penalty = member(base, "turn_duration_penalties", "turn_penalty/duration", "<i2")
    if len(weight) != len(edges) or len(penalty) != len(edges) or np.any(penalty < 0):
        raise ValueError("Unsupported turn penalties")
    mapping = np.full(
        len(member(base, "ebg_nodes", "ebg_node_data/nodes", width=3)), -1, "i4"
    )
    mapping[graph.state_ids] = np.arange(len(graph.state_ids))
    s, t = mapping[edges[:, 0]], mapping[edges[:, 1]]
    rows = np.flatnonzero((s >= 0) & (t >= 0))
    rows = rows[np.argsort(s[rows], kind="stable")]
    if not np.array_equal(t[rows], graph.successors) or not np.array_equal(
        np.bincount(s[rows], minlength=len(graph.state_ids)),
        np.diff(graph.turn_offsets),
    ):
        raise ValueError("Turn graph mismatch")
    ids = edges[rows, 2]
    # Check every packed span and vertex delay against the independent
    # edge-based travel times, including turns.
    bits = graph.state_geometry
    total = np.zeros(len(bits), "i8")
    for row in (0, 1):
        times = np.bincount(
            graph.geometry,
            weights=np.rint(10 * (seconds[row] + delay[row])),
            minlength=len(graph.geometry_offsets) - 1,
        )
        use = (bits >> 31) == 1 - row
        total[use] = times[bits[use] & 0x7FFFFFFF]
    if np.any(total[s[rows]] + penalty[ids] != (edges[rows, 5] & 0x3FFFFFFF)):
        raise ValueError("Edge and segment travel times disagree")
    # Standard car profile assigns the maximum penalty on entry to
    # restricted roads. Do not trade private access for energy.
    return np.where(weight[ids] == 32767, np.inf, penalty[ids] / 10).astype("f4")
