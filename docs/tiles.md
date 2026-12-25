# Spatial road tiles

The [England release](https://huggingface.co/datasets/pgodlews/neve-roads-england) uses the 8 October 2026 UK OpenStreetMap snapshot and the OSRM 26.4.1 car profile. The [original graph](format.md) and its tiles support the same queries. Use a matching OSRM instance for new routes. A downloaded graph can analyse existing annotated routes offline. It cannot snap or route new waypoints by itself.

## Use a subset

```python
from neve_roads import Graph, download

path = download((-1.65, 53.73, -1.45, 53.87), "leeds.nrb")
with Graph(path) as roads:
    print(roads.metadata["tiles"], roads.metadata["spans"])
```

Coordinates are west, south, east, north in WGS84 degrees. A positive area of intersection selects the entire cell. The [map](https://pgodlews.github.io/neve-roads/) also accepts a simple polygon. A region can include land outside England or gaps in LiDAR coverage. Unsupported spans remain gaps in the elevation model.

Both downloaders use the same pinned Hugging Face revision. They check each tile's byte count and SHA-256 digest. The CLI writes a new bundle without overwriting existing files. The browser builds a Blob in memory, so use the CLI for large subsets. For all of England, download the preassembled country bundle and compare its digest with [SHA256SUMS](https://huggingface.co/datasets/pgodlews/neve-roads-england/resolve/main/SHA256SUMS).

The reader accepts a graph directory, one `.nrt` file, or a `.nrb` bundle. Bundles expand in RAM when opened. Budget several GB for the national bundle. A local v1 directory is memory mapped and is a better choice for repeated low-memory national queries. Keep downloads from trusted sources. Checksums inside a bundle detect corruption and do not authenticate the publisher.

## Export and test offline

```sh
neve-roads tile data/england data/tiles
neve-roads download local.nrb --directory data/tiles --bbox -1.65 53.73 -1.45 53.87
neve-roads inspect local.nrb
```

Use a default delta graph and an empty destination. The exporter works directly from stored height codes. It does not resample or quantise again. Tiles use an integer microdegree grid with origin (-180, -90), width 0.2° and height 0.125°. A road geometry belongs to every cell touched by its land spans' bounding boxes. Ferries attach to coastal cells to avoid creating sea coverage. The reader deduplicates shared spans and states, then retains only turns with both endpoints present. Local array indices can differ across bundles. Use OSM node IDs or original OSRM state IDs for cross-bundle comparisons. A bundle cannot mix graph fingerprints.

## Binary layout

All numeric fields are little endian. See [the decoder](../src/neve_roads/tiles.py) and [exporter](../src/neve_roads/tiling.py).

- `catalog.json` contains the build fingerprint, source metadata, error bound and cell records with bounds, sizes and digests. The build identifier is SHA-256 over the concatenated raw SHA-256 digests of the source NPY files, manifest and delta stream in filename order.
- A tile starts with `NRT1`, 32 bytes of build identifier, uint16 column and row, float64 error bound, and five uint32 counts for nodes, spans, states, turns and samples. A single checksummed Zstandard frame stores the fixed typed columns listed in `COLUMNS`. The two node references are tile-local. Span IDs, geometry IDs, directed state IDs and successor IDs preserve source identities. Height codes are uint16 differences with modular prefix sums and 65535 for missing data.
- A bundle starts with `NRB1`, a uint32 UTF-8 header length, a filtered JSON catalogue and the unmodified tile bytes in catalogue order. Both the CLI and the map generate this format. Opening a single tile checks its compressed frame. For independent verification compare its SHA-256 with the pinned catalogue.

The England tiles occupy 604,402,489 bytes before the bundle header. Reassembly reproduced 22,529,220 spans, 22,442,824 turns and 131,985,968 elevation positions. All 99 saved public route alternatives matched the original graph, including 82 crossing cell boundaries. Eight alternatives inside the Leeds tile set matched, including five crossing boundaries. These counts include routes below the coverage threshold used in [the separate energy benchmark](benchmark.md).

## Explorer development

The Pages workflow verifies and unpacks the atlas from Hugging Face. To preview locally from the repository root, run the download and checksum steps from [pages.yml](../.github/workflows/pages.yml), then `python -m http.server 8000 --directory site`. Use localhost or HTTPS for the browser's digest API. The frontend uses bundled Leaflet 1.9.4 under its [BSD licence](../site/vendor/leaflet.LICENSE).

To regenerate the backdrop use the build environment with SciPy and Pillow. Run `python scripts/render_atlas.py data/england data/tiles site/atlas` and `python scripts/extract_places.py data/united-kingdom-latest.osm.pbf work/england/region.geojson site/places.json`. The renderer is designed for the England snapshot. Shading interpolates ground samples along roads. The explorer uses the images for orientation only. Downloaded heights come directly from the graph.

## Data terms

© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The derived database and settlement index are available under the [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Contains Environment Agency information © Environment Agency copyright and/or database right 2022. All rights reserved. Licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See [full data credits](../README.md#development-and-licensing).
