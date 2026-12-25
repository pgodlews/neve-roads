# Névé Roads

![An orange route winds through a village and over contoured hills, with junctions and elevation samples marked along the road.](docs/assets/neve-roads.webp)

**How much extra energy does the hill cost?** Névé Roads combines OpenStreetMap roads with 1 m LiDAR terrain to compare climbs, gradients and estimated EV energy use along OSRM routes. OSRM finds the routes. Névé Roads reads their elevation profiles offline.

The Python library and command-line tool can build a directed road graph, look up a road segment by its OSM node IDs and score route alternatives. The [England build](docs/format.md) covers **491,369 km** of road geometry in **1.48 GB**.

## Getting started

This repository includes the library, graph builder, examples and tests. The prebuilt England graph, OSM extract and LiDAR tiles are separate from the code. There is currently no graph download on GitHub.

- **Building your first graph?** Start with [the Bristol example](#build-a-bristol-graph) and one 21 MB terrain tile. You still need the UK routing files.
- **Building for England?** Follow the [build instructions](#build-a-graph) with OSRM 26.4.1 and [Névé England LiDAR](https://huggingface.co/datasets/pgodlews/neve-england-lidar-1m).
- **Already have a graph?** [Read a graph](#read-a-graph) with Python or the CLI. The default reader needs only NumPy and Zstandard.

## Why keep the whole profile?

Two OSRM alternatives across Bristol started and ended at the same elevations. Both lost about 15 m overall. The hillier route climbed another 23 m along the way.

| Bristol alternative | Distance | Ascent | Descent | Energy on flat ground | Energy with terrain |
|---|---:|---:|---:|---:|---:|
| A | 3.16 km | 52.5 m | 67.2 m | 296 Wh | 323 Wh |
| B | 3.42 km | 75.7 m | 90.4 m | 320 Wh | 403 Wh |

Both had complete modelled coverage. This example holds speed at 50 km/h and vehicle mass at 2,000 kg to isolate terrain. These are physics estimates. See [measurements and limitations](docs/benchmark.md) for the assumptions and a comparison across 91 routes.

## Read a graph

Use Python 3.11 or later. From a checkout, install the package and inspect an existing graph in `data/england`.

```sh
python -m pip install .
neve-roads inspect data/england
```

Ask the **same OSRM instance used for the build** for full GeoJSON and node and distance annotations. Use your own service for private journeys.

```sh
curl -fsS 'http://localhost:5000/route/v1/driving/-2.617,51.453;-2.598,51.470?overview=full&geometries=geojson&annotations=nodes,distance&alternatives=3' > data/routes.json
neve-roads route data/england data/routes.json --speed-kmh 50
```

```python
import json
from pathlib import Path
from neve_roads import Graph

response = json.loads(Path("data/routes.json").read_text())
with Graph("data/england") as roads:
    route = response["routes"][0]
    profile = roads.route(route)
    print(profile.summary())
    print(profile.energy(speed_kmh=50, mass_kg=2000))
    for distance_m, grade_pct in profile.grades():
        print(len(distance_m), "intervals", grade_pct.min(), grade_pct.max())

    # Raw ground along a directed pair of consecutive OSM nodes
    u, v = route["legs"][0]["annotation"]["nodes"][:2]
    segment = roads.edge(u, v)
    print(segment.distance_m, segment.elevation_m, segment.flags)

    # Local directed state IDs preserve OSRM's separate via-way states
    print(list(roads.state_spans(0)), roads.turns(0))
```

`edge` raises `KeyError` on an absent or forbidden direction. It exposes **raw ground**, including under structures. Route summaries exclude bridges, tunnels, covered roads, fords, ferries, missing heights, suspect grades and unmatched spans. They report the fraction of modelled horizontal distance. Inspect `coverage` and `modelled_m` before comparing routes. Energy is null when no part can be modelled. No network request is made by the reader.

## Build a graph

Both Bristol and England use the same setup. Run the commands from the repository root.

1. Install the builder on a little-endian Linux host. The full build was tested with Python 3.12. Allow space for the PBF, OSRM files, 26.38 GB of compact terrain, a 2.2 GB work directory and the output. A 32 GB or larger RAM budget is recommended for the UK input.
2. Use a matching [Geofabrik UK extract](https://download.geofabrik.de/europe/united-kingdom.html) and OSRM **26.4.1** car extraction. Keep the original PBF and the extracted `.osrm.geometry`, `.osrm.nbg_nodes`, `.osrm.ebg_nodes` and `.osrm.ebg` files together. For a fresh extract, use [osrm-extract](https://github.com/Project-OSRM/osrm-backend/tree/v26.4.1) with the car profile. The OSRM prefix ending in `.osrm` need not itself exist.
3. Install the OSTN15 transformation grid and select the DTM layer. An existing mirror of the pinned compact DTM can be used read-only. Point `--dtm` at the directory containing the NVPK files. The packaged manifest checks file sizes and digests. The download command can be omitted for an existing mirror.

```sh
python -m pip install '.[build]'
mkdir -p data/proj
curl -fLsS https://cdn.proj.org/uk_os_OSTN15_NTv2_OSGBtoETRS.tif -o data/proj/uk_os_OSTN15_NTv2_OSGBtoETRS.tif
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

### Build a Bristol graph

After the [shared setup](#build-a-graph), run these commands to build a small graph using the [Bristol boundary](examples/bristol.geojson) and one 21 MB tile. The importer still reads the UK topology.

```sh
python scripts/fetch_dtm.py data/demo --tiles ST57
neve-roads build --pbf data/united-kingdom-latest.osm.pbf \
  --osrm data/united-kingdom-latest.osrm --dtm data/demo --grid data/proj \
  --mask examples/bristol.geojson --work work/bristol --output data/bristol
```

### Build the England graph

After the [shared setup](#build-a-graph), download all 26.38 GB of compact terrain or use a local mirror.

```sh
python scripts/fetch_dtm.py data/compact
neve-roads build --pbf data/united-kingdom-latest.osm.pbf \
  --osrm data/united-kingdom-latest.osrm --dtm data/compact --grid data/proj \
  --work work/england --output data/england --workers 6
```

### Build options

An interrupted sampling run can resume with identical inputs and directories. Start with empty directories for a new build. The output is ready once `manifest.json` exists.

| Option | Default | Effect |
|---|---|---|
| `--relation` | 58447 | England administrative boundary from the PBF |
| `--mask` | unset | Override with a WGS84 GeoJSON polygon or multipolygon |
| `--step` | 5 | Maximum spacing in metres, including both ends of each non-ferry span |
| `--codec` | delta | Indexed, checksummed Zstandard blocks or native Névé with `nvpk` |
| `--error-m` | 0.02 | Additional height error bound from 0.02 to 0.50 m |

Install `.[nvpk]` to read native NVPK output. The source LiDAR profile is independent of the output codec. The downloader also supports `--profile standard` for the ±5 mm source. See [format and scope](docs/format.md) and [compression measurements](docs/benchmark.md).

## Related projects

* [OSRM](https://github.com/Project-OSRM/osrm-backend) supplies the access rules, topology and [route annotations](https://project-osrm.org/docs/v26.6.1/http.html). The private binary layout is version-specific.
* [Valhalla](https://github.com/valhalla/valhalla/blob/master/src/mjolnir/elevationbuilder.cc) already encodes elevation along edges, including special treatment of bridges and tunnels. [GraphHopper](https://github.com/graphhopper/graphhopper/blob/master/docs/core/elevation.md) supports elevation providers and custom sources.
* [Charge](https://github.com/TheMarex/charge) explores EV routing with slope, speed and charging. [OSMnx](https://osmnx.readthedocs.io/en/stable/user-reference.html#module-osmnx.elevation) adds raster heights and grades to Python street graphs.

Névé Roads is for teams that already use OSRM and want high-resolution profiles, explicit data gaps and a small offline query library.

## Development and licensing

Run `uv sync --extra build` then `uv run --extra build pytest`. Tests use synthetic data. Report issues with the OSRM version, graph manifest and a public reproduction case. Please keep private route histories and credentials out of reports.

The [MIT licence](LICENSE) covers the code. Data retains its own terms. Credit **© OpenStreetMap contributors** under the [Open Database Licence 1.0](https://www.openstreetmap.org/copyright). Apply ODbL attribution and share-alike requirements when distributing an OSM-derived database. Contains Environment Agency information © Environment Agency copyright and/or database right 2022. All rights reserved. Licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See the [dataset card](https://huggingface.co/datasets/pgodlews/neve-england-lidar-1m) and [PROJ grid metadata](https://cdn.proj.org/). No OSM extract, LiDAR raster or generated graph is bundled.
