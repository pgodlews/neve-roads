"""Read-only adapter for OSRM 26.4.1 (little endian)."""

import tarfile
from pathlib import Path

import numpy as np


def member(base, suffix, name, dtype="<u4", width=1):
    path = f"{base}.{suffix}"
    with tarfile.open(path, "r:") as archive:
        if archive.extractfile("osrm_fingerprint.meta").read(8) != b"OSRN\x1a\x04\x018":
            raise ValueError("This adapter requires OSRM 26.4.1")
        item = archive.getmember("/common/" + name)
        rows, leftover = divmod(item.size, np.dtype(dtype).itemsize * width)
        if leftover or not item.isfile():
            raise ValueError(f"Unexpected layout for {name}")
        return np.memmap(
            path, dtype, "r", item.offset_data, (rows, width) if width > 1 else (rows,)
        )


def unpack(words, n):
    pos = np.arange(n, dtype="u8") * 34
    j, shift = pos >> 6, pos & 63
    return ((words[j] >> shift) | (words[j + 1] << (64 - shift))) & ((1 << 34) - 1)


def keys(a, b):
    return (np.minimum(a, b).astype("u8") << 32) | np.maximum(a, b)


def tags_for_edges(ids, a, b, pairs):
    x, y = np.searchsorted(ids, pairs[:, :2]).T
    valid = (x < len(ids)) & (y < len(ids))
    valid[valid] &= (ids[x[valid]] == pairs[valid, 0]) & (
        ids[y[valid]] == pairs[valid, 1]
    )
    unique, loc = np.unique(
        keys(x[valid].astype("u4"), y[valid].astype("u4")), return_inverse=True
    )
    mask = np.zeros(len(unique) + 1, "u1")
    np.bitwise_or.at(mask, loc, pairs[valid, 2].astype("u1"))
    k = keys(a, b)
    idx = np.searchsorted(unique, k)
    idx[np.append(unique, np.uint64(0xFFFFFFFFFFFFFFFF))[idx] != k] = len(unique)
    return mask[idx]


def topology(base, work, output):
    import shapely as sh

    work, output = Path(work), Path(output)
    output.mkdir(exist_ok=True, parents=True)
    coords = member(base, "nbg_nodes", "nbn_data/coordinates", "<i4", 2)
    ids = unpack(
        member(base, "nbg_nodes", "nbn_data/osm_node_ids/packed", "<u8"), len(coords)
    )
    if not np.all(ids[1:] > ids[:-1]):
        raise ValueError("Unexpected node ID packing")
    region = sh.from_geojson((work / "region.geojson").read_text())
    sh.prepare(region)
    inside = sh.contains_xy(region, coords[:, 0] * 1e-6, coords[:, 1] * 1e-6)
    print("Inside region", inside.sum(), flush=True)
    index = member(base, "geometry", "segment_data/index")
    nodes = member(base, "geometry", "segment_data/nodes")
    states = member(base, "ebg_nodes", "ebg_node_data/nodes", width=3)[:, 0]
    dirs = np.zeros(len(index) - 1, "u1")
    np.bitwise_or.at(
        dirs, states & 0x7FFFFFFF, np.where(states >> 31, 1, 2).astype("u1")
    )
    if index[0] or index[-1] != len(nodes) or np.any(index[1:] <= index[:-1]):
        raise ValueError("Invalid geometry offsets")
    keep = (nodes[:-1] != nodes[1:]) & (inside[nodes[:-1]] | inside[nodes[1:]])
    keep[index[1:-1] - 1] = False
    gid = np.repeat(np.arange(len(dirs), dtype="u4"), np.diff(index))[:-1][keep]
    a, b = nodes[:-1][keep], nodes[1:][keep]
    if not len(a) or not np.all(dirs[gid]):
        raise ValueError("Empty region or orphaned geometry")
    used = np.zeros(len(ids), bool)
    used[a] = used[b] = True
    local = np.cumsum(used, dtype="u4") - 1
    a, b, ids, coords = local[a], local[b], ids[used], coords[used]
    print(
        "Nodes",
        len(ids),
        "spans",
        len(a),
        "geometries",
        np.count_nonzero(np.diff(gid)) + 1,
        flush=True,
    )
    length = project(work, coords, a, b)
    flags = tags_for_edges(ids, a, b, np.load(work / "tagged.npy"))
    print(
        "Kilometres",
        length.sum(dtype=float) / 1000,
        "tagged",
        np.count_nonzero(flags),
        flush=True,
    )
    k = keys(a, b)
    order = np.argsort(k, kind="stable").astype("u4")
    for name, value in {
        "ids": ids,
        "coords": coords,
        "src": a,
        "dst": b,
        "geometry": gid,
        "directions": dirs[gid],
        "length": length,
        "flags": flags,
        "key": k[order],
        "order": order,
    }.items():
        np.save(output / f"{name}.npy", value)
    print("Topology written", flush=True)


def project(work, coords, a, b):
    import json

    from pyproj.transformer import TransformerGroup

    group = TransformerGroup(4326, 27700, always_xy=True)
    if not group.best_available:
        raise ValueError("Install the OSTN15 grid as described in README.md")
    transformer = group.transformers[0]
    (work / "projection.json").write_text(
        json.dumps({"crs": 27700, "transform": transformer.description})
    )
    xy = np.column_stack(
        transformer.transform(coords[:, 0] * 1e-6, coords[:, 1] * 1e-6)
    )
    # Cross-border ferry endpoints can lie outside the OSTN15 grid.
    outside = ~np.isfinite(xy).all(axis=1)
    if outside.any():
        fallback = group.transformers[1]
        xy[outside] = np.column_stack(
            fallback.transform(
                coords[outside, 0] * 1e-6, coords[outside, 1] * 1e-6, errcheck=True
            )
        )
        print("Outside projection grid", outside.sum(), flush=True)
    np.save(work / "xy.npy", xy)
    length = np.hypot(*(xy[b] - xy[a]).T).astype("f4")
    return length


def turns(base, output):
    """Induce a graph on full directed geometries. Keep via-way state copies."""
    output = Path(output)
    geom, src, dst = (
        np.load(output / f"{n}.npy", mmap_mode="r") for n in ("geometry", "src", "dst")
    )
    index = member(base, "geometry", "segment_data/index")
    nodes = member(base, "geometry", "segment_data/nodes")
    states = member(base, "ebg_nodes", "ebg_node_data/nodes", width=3)[:, 0]
    edges = member(base, "ebg", "edge_based_edge_list", width=6)
    if not np.all(edges[:, 5] >> 30 == 1):
        raise ValueError("Unsupported transition flags")
    # Require all non-repeated steps in a geometry, including at the boundary.
    valid = np.r_[nodes[1:] != nodes[:-1], False]
    valid[index[1:] - 1] = False
    counts = np.add.reduceat(valid, index[:-1])
    retained = np.bincount(geom, minlength=len(counts))
    full = (retained == counts) & (counts > 0)
    if np.any((geom[1:] == geom[:-1]) & (src[1:] != dst[:-1]) & full[geom[1:]]):
        raise ValueError("Disconnected complete geometry")
    at = np.r_[0, np.cumsum(retained)].astype("u4")
    keep = full[states & 0x7FFFFFFF]
    original = np.flatnonzero(keep).astype("u4")
    mapping = np.cumsum(keep, dtype="u4") - 1
    s, t = edges[:, :2].T
    take = keep[s] & keep[t]
    s, t = mapping[s[take]], mapping[t[take]]
    g = states[keep] & 0x7FFFFFFF
    forward = states[keep] >> 31
    u, v = src[at[g]], dst[at[g + 1] - 1]
    if np.any(np.where(forward, v, u)[s] != np.where(forward, u, v)[t]):
        raise ValueError("Disconnected turn")
    offsets = np.r_[0, np.cumsum(np.bincount(s, minlength=len(g)))].astype("u4")
    for name, value in {
        "geometry_offsets": at,
        "state_ids": original,
        "state_geometry": states[keep],
        "turn_offsets": offsets,
        "successors": t[np.argsort(s, kind="stable")],
    }.items():
        np.save(output / f"{name}.npy", value)
    print("States", len(original), "turns", len(s), flush=True)
