"""Generate an offline settlement search index from a PBF and build region."""

import json
import sys
from pathlib import Path

import osmium as o
import shapely as sh


def extract(pbf, region_file, out):
    region = sh.from_geojson(Path(region_file).read_text())
    sh.prepare(region)
    places = []
    kinds = ["city", "town", "village"]
    for node in o.FileProcessor(pbf, o.osm.NODE).with_filter(
        o.filter.TagFilter(*[("place", v) for v in kinds])
    ):
        name = node.tags.get("name")
        x, y = node.location.lon, node.location.lat
        if name and len(name) < 60 and sh.contains_xy(region, x, y):
            places.append(
                [name, round(x, 5), round(y, 5), kinds.index(node.tags["place"])]
            )
    places.sort(key=lambda t: (t[3], t[0]))
    Path(out).write_text(json.dumps(places, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    extract(*sys.argv[1:])
