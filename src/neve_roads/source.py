"""Small, bounded readers for OSM-sourced region and structure metadata."""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

BRIDGE, TUNNEL, COVERED, FERRY, LAYER, FORD = 1, 2, 4, 8, 16, 32
STRUCTURE = BRIDGE | TUNNEL | COVERED
STEEP, GAP = 64, 128


def flag(tags):
    mask = 0
    for key, bit in (
        ("bridge", BRIDGE),
        ("tunnel", TUNNEL),
        ("covered", COVERED),
        ("layer", LAYER),
        ("ford", FORD),
    ):
        if tags.get(key) not in (None, "no", "false", "0"):
            mask |= bit
    if tags.get("route") in ("ferry", "shuttle_train"):
        mask |= FERRY
    return mask


def boundary(pbf, relation):
    """Assemble a complete administrative relation using its explicit rings."""
    import osmium as osm
    import shapely as sh

    def by_id(kind, ids):
        return osm.FileProcessor(pbf, kind).with_filter(osm.filter.IdFilter(ids))

    members = {}
    for rel in by_id(osm.osm.RELATION, [relation]):
        members = {
            m.ref: m.role
            for m in rel.members
            if m.type == "w" and m.role in ("outer", "inner")
        }
    if not members:
        raise ValueError(f"No boundary ways for relation {relation}")
    ways = {
        w.id: [node.ref for node in w.nodes] for w in by_id(osm.osm.WAY, list(members))
    }
    if set(ways) != set(members):
        raise ValueError("Incomplete boundary in PBF. Supply an explicit GeoJSON mask.")
    wanted = {ref for refs in ways.values() for ref in refs}
    coords = {n.id: (n.lon, n.lat) for n in by_id(osm.osm.NODE, list(wanted))}

    def rings(role):
        segments = [
            sh.LineString([coords[node] for node in ways[wid]])
            for wid, kind in members.items()
            if kind == role
        ]
        if not segments:
            return sh.Polygon()
        polys, cuts, dangles, invalid = sh.polygonize_full(segments)
        if not all(g.is_empty for g in (cuts, dangles, invalid)):
            raise ValueError(f"Open or invalid {role} boundary")
        return sh.union_all(sh.get_parts(polys))

    result = rings("outer").difference(rings("inner"))
    if result.is_empty or not result.is_valid:
        raise ValueError("Invalid region")
    return result


def metadata(pbf, work, relation=58447, mask=None):
    """Collect tagged node pairs without a full in-memory node location index."""
    import osmium as osm
    import shapely as sh

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    region = (
        sh.from_geojson(Path(mask).read_text()) if mask else boundary(pbf, relation)
    )
    if (
        region.geom_type not in ("Polygon", "MultiPolygon")
        or not region.is_valid
        or region.is_empty
    ):
        raise ValueError("Provide a valid WGS84 polygon")
    (work / "region.geojson").write_text(sh.to_geojson(region))
    print("Region", region.bounds, flush=True)
    ways = osm.FileProcessor(pbf, osm.osm.WAY).with_filter(
        osm.filter.KeyFilter("bridge", "tunnel", "covered", "layer", "ford", "route")
    )
    pairs = []
    counts = Counter()
    for w in ways:
        if "highway" not in w.tags and w.tags.get("route") not in (
            "ferry",
            "shuttle_train",
        ):
            continue
        flags = flag(w.tags)
        if not flags:
            continue
        nodes = [n.ref for n in w.nodes]
        counts[flags] += 1
        pairs.extend(
            (min(a, b), max(a, b), flags)
            for a, b in itertools.pairwise(nodes)
            if a != b
        )
    np.save(work / "tagged.npy", np.asarray(pairs, dtype="<u8").reshape(-1, 3))
    print("Tagged ways", sum(counts.values()), "pairs", len(pairs), flush=True)
    (work / "source.json").write_text(
        json.dumps({"relation": None if mask else relation, "tagged_pairs": len(pairs)})
    )
