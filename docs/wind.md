# Directional wind shelter

The experimental wind model adjusts aerodynamic drag during graph search and final scoring. Wind is off by default. A route can be scored with wind even if no surface height data is available.

## Try it

Follow the [routing example](routing.md) to prepare the timing files, graph and Leeds reference. Wind components are **air velocity towards east and north** at 10 m above ground, in m/s. A wind from the west moving east at 5 m/s is `--wind 5 0`.

```sh
neve-roads eco data/england data/united-kingdom-latest.osrm leeds-route.json \
  --jit --wind 5 0
```

By default, 60% of the input speed reaches the vehicle. For directional shelter, install the build dependencies with `python -m pip install '.[build]' numba`, set up the [OSTN15 grid](../README.md#build-a-graph) and supply the profile root of the local [England LiDAR mirror](https://huggingface.co/datasets/pgodlews/neve-england-lidar-1m). Use files for the road area and a 110 m margin across tile boundaries. The root must contain `dtm/` and `dsm_first/` with 1 m resolution, 10 km BNG squares in NVPK format. Add `vom/` to distinguish vegetation from solid obstacles. The DTM alone used for graph construction is insufficient.

```sh
neve-roads eco data/england data/united-kingdom-latest.osrm leeds-route.json \
  --jit --wind 5 0 --lidar data/lidar/compact --grid data/proj
```

Inspect `energy.shelter_coverage`. This is the distance fraction using LiDAR instead of fallback or tunnel rules. Check `energy.coverage` separately for terrain support. An unmodelled surface, a bridge or a cache miss uses the uniform wind fraction. Covered stretches and tunnels use zero wind. Wind-free scores report null shelter coverage.

## Search with buildings and terrain

For a fixed wind, the router adjusts the aerodynamic cost on each directed road **before** it runs Dijkstra. This lets wind change which roads become candidates. Supply either air velocity components or a meteorological bearing in degrees clockwise from true north and a speed in metres per second. A 16 m/s wind **from the west** is `--wind-from 270 16`, equivalent to `--wind 16 0`. Omitting both leaves wind disabled.

The CLI combines the wind search with the original calm candidates, then ranks the union under the requested conditions. The time limit applies to the final ranking. The search clips negative drag to zero if wind overtakes the car, keeping costs nonnegative. Final scoring uses the full signed drag projection, smoothed speeds and terrain profiles. Both models assume a constant drag area at all yaw angles.

### Build a reusable road index

Install the [graph build dependencies](../README.md#build-a-graph), the projection grid and the local LiDAR profile described above. For OSM building reconstruction install `python -m pip install rasterio` and use a **local** OSM extract from the same snapshot with a margin around the study area. The example uses osmium-tool to retain complete building geometries. Supply the v1 graph directory that will be used for routing.

```sh
osmium extract -s smart -b -1.68,53.71,-1.42,53.89 \
  data/united-kingdom-latest.osm.pbf -o data/leeds.osm.pbf
neve-roads shelter data/england data/leeds.nrw \
  --bbox -1.65 53.73 -1.45 53.87 --osm data/leeds.osm.pbf \
  --lidar data/lidar/compact --grid data/proj --radius 110 --spacing 15 --workers 4

neve-roads eco data/england data/united-kingdom-latest.osrm leeds-route.json \
  --road-shelter data/leeds.nrw --wind-from 270 16 --max-seconds 1100 --jit
```

Omit `--osm` for LiDAR alone. Rectangle mode holds the building extract in memory, so use a local extract with a margin. It covers eligible spans whose midpoint falls in the rectangle. Long spans use evenly spaced subdivision centres, at most 15 m apart by default. Choose a radius from 30 to 250 m. Ten samples per ray extend from 5 m to the chosen radius. Directional speed fractions are rotated to true north and averaged along the span. At least half the sampled locations must support a sector.

### Choose a wind profile

Wind is optional. For terrain only, skip the shelter build and omit wind arguments from `eco`. For uniform exposure use `--wind-from` without `--road-shelter`. The default **when creating a shelter file** is `balanced`. The same router accepts all five encodings.

| `--profile` | Encoding | Code per complete span |
| --- | --- | ---: |
| `micro` | One learned profile from a dictionary of up to 256 | 1 byte |
| `compact` | First profile plus a residual correction | 2 bytes |
| `balanced` | RVQ24, first profile plus two corrections | 3 bytes |
| `precision` | Mean and five Fourier harmonics with fitted quantisation levels | 5 bytes |
| `lossless` | Sixteen original directional values | 16 bytes |

These widths exclude shared decoder data, span identifiers, metadata and lossless exceptions. The new `.nrw` sidecar uses a graph fingerprint, delta-coded span IDs and a checksummed Zstandard frame. Missing or out-of-range profiles are stored exactly. The decoder expands the 16 values per span at load time. The disk savings do not carry over to steady-state table memory. No PyTorch, LiDAR, OSM reader or projection grid is required to read a built road index.

For a reusable master add `--profile lossless` to `shelter`. Repack a lossless master or an original v1 road `.shelter.npz` without running the LiDAR builder again.

```sh
neve-roads compress-wind data/england data/leeds-lossless.nrw data/leeds.nrw
neve-roads compress-wind data/england data/leeds-lossless.nrw data/leeds-small.nrw --profile compact
```

In Python, call `index.save(path, profile="balanced")` and inspect `RoadShelter.load(graph, path).profile`. The sparse point cache described below uses its own format. A road index must match the graph's span order, coordinates and flags. Rebuild it for a separately tiled or reordered graph. See the [compression experiments and benchmark results](wind-results/README.md).

### Build the full graph in resumable tiles

Use `--work` in place of `--bbox` for the whole graph. Supply a dedicated empty work directory and a matching OSM snapshot. The optional prefilter below retains referenced objects. The build accepts the unfiltered snapshot as well.

```sh
osmium tags-filter data/united-kingdom-latest.osm.pbf wr/building wr/building:part -o data/buildings.osm.pbf
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 neve-roads shelter data/england data/england.nrw \
  --work work/england-wind --lidar data/lidar/compact --grid data/proj \
  --osm data/buildings.osm.pbf --workers 4
```

Run the same command after interruption. The builder partitions road samples and building footprints, then checkpoints 10 km British National Grid squares. It reads neighbouring LiDAR chunks and duplicates relevant polygons within a 250 m margin so rays work across seams. It rejoins subdivision samples in graph order before averaging and trains a single shared model for the entire index. Change the output profile without rebuilding completed squares. Use a new work directory if the source, projection, graph or sampling settings change. The resume check covers graph identity, OSM content and LiDAR file inventory, sizes and modification times. It assumes the sources are immutable during a run. Do not run concurrent builds against the same directory.

Allow a few GB per worker in addition to the graph, national arrays and temporary OSM node index. Start with one worker on a small machine. The OSTN15 projection and tile layout currently target Great Britain. Monitor `valid_fraction`, `complete_spans` and `unsupported_spans` in the output. Unsupported sectors retain the normal fallback behaviour.

In rectangle mode, the rectangle determines **coverage**, not a routing boundary. Roads outside the index receive the uniform 60% fallback. Check shelter coverage before comparing paths. Without `--road-shelter`, search uses uniform exposure. The existing `--lidar` option builds finer sample-level shelter for final scoring only.

### What reconstruction means

The builder extrudes OSM building and ground-level building-part polygons, retaining courtyard holes. Heights come from `height` in metres or feet, then `building:levels` at 3 m per level. Otherwise it uses one interior LiDAR surface-minus-ground sample between 2 and 500 m unless mapped as vegetation. Ambiguous footprints without a usable height are omitted. The tallest overlapping footprint supplies a solid obstacle. Each ray uses the greater of this obstacle and the vegetation-adjusted surface, so that a roof is never added twice. This is a simplified height model. Irregular roofs, outdated footprints, local flow acceleration and turbulence can affect real wind.

### Python search

Using the graph, timings, vehicle and snaps in the [routing example](routing.md), build one router per steady weather scenario and reuse it across endpoints.

```python
from neve_roads.road_wind import RoadShelter
from neve_roads.wind import Wind

index = RoadShelter.load(graph, "data/leeds.nrw")
wind = Wind.from_bearing(speed=16, direction=270, shelter=index)
router = Router(graph, times, car, wind=wind, jit=True)
paths = router.candidates(start, end, include_calm=True)
for kwh, estimate, route in rank(graph, paths, car, wind=wind, max_seconds=1100):
    print(kwh, estimate.seconds, estimate.shelter_coverage)
```

Time-dependent callbacks and sparse point caches are supported for final scoring only. The graph search uses a steady wind and the road index. Never treat a lower modelled cost as evidence that driving conditions are safe.

## Reuse a sparse shelter index

Python can score a list of existing routes without loading the timing adapter. Each needs full GeoJSON plus aligned node, distance and moving duration annotations, and total duration in seconds.

```python
import json
from pathlib import Path

from pyproj import datadir
from neve_roads import Graph
from neve_roads.energy import rank
from neve_roads.shelter import Shelter
from neve_roads.wind import Wind, build_routes

datadir.append_data_dir("data/proj")
routes = json.loads(Path("candidates.json").read_text())["routes"]
index = build_routes("data/lidar/compact", routes, workers=4)
index.save("data/example.shelter.npz")

with Graph("data/england") as graph:
    cache = Shelter.load("data/example.shelter.npz")
    wind = Wind((5.0, 0.0), shelter=cache)
    for kwh, estimate, route in rank(graph, routes, wind=wind):
        print(kwh, estimate.shelter_coverage)
```

The example stores a directional profile for each unique 1 m grid cell visited by the scoring samples. A cache holds cell positions, **which can reveal private routes**. Keep it private. Rebuild when changing routes, sampling, source rasters or model assumptions. The index is reusable across wind conditions. Reading it requires pyproj and the projection grid, but no original LiDAR packs.

For time-varying wind, pass a function as the first argument of `Wind`. It receives NumPy arrays of elapsed seconds since departure, longitude and latitude. Return east and north arrays in m/s. Use the departure timestamp to convert elapsed time to UTC for your weather source. Interpolate components separately to avoid discontinuities at north. Elapsed time follows the speed profile rescaled to the route ETA. Missing or nonfinite weather raises an error. For controlled comparisons use `Wind((5, 0), fallback=0.6)` or `Wind((5, 0), cache, average=True)` to average all directions at each location.

## Model and limitations

1. Sample the scoring grid at up to 5 m intervals. From each cell centre, trace 16 rays clockwise from grid north, sampling at 5, 8, 12, 16, 22, 30, 42, 58, 80 and 110 m. Use the ground elevation at the road plus 1.5 m as the reference height.
2. Use bare terrain plus the positive first-return height above ground. Where mapped vegetation is at least 2.5 m tall, reduce the overlapping canopy height by half. Treat unclassified surface returns as solid. With fewer than eight valid ground/surface pairs, leave the sector unsupported.
3. For each sector take the largest positive vertical rise above the reference divided by horizontal range, or zero on an open horizon. Set the speed fraction to `0.15 + 0.60 / (1 + 4 × slope)`. Smooth adjacent sectors with weights ¼, ½, ¼ and encode fractions in steps of 0.005. Use 255 for missing data.
4. Project true north into the grid and interpolate between the sectors pointing **upwind**. For road speed v, signed headwind h and crosswind c, the along-road drag is `0.5 × ρ × CdA × (v+h) × hypot(v+h, c)`. The energy model then applies traction and regeneration limits.

The radii, permeability and attenuation curve are modelling assumptions. They are uncalibrated for individual vehicles. This model omits turbulence, seasonal foliage, local wind acceleration, gusts, and changes in vehicle drag coefficient with yaw. Sparse rays can miss narrow features. The Environment Agency composite combines surveys from different years. Terrain, vegetation and buildings may have changed. Treat differences as sensitivity estimates and validate on independent trips.

## Reproduce a wind-dependent route choice

After building the Leeds index above, run the synthetic example with Numba installed.

```sh
python examples/leeds_wind.py data/england data/united-kingdom-latest.osrm data/leeds.nrw
```

The example searches the whole graph twice, with 16 m/s from the east and west, retaining calm candidates and applying a 1,521 s time limit. It then scores both winners under all three scenarios using a common net height reference. On the October 2026 England graph these routes are about 14.5 km each. The estimated difference is less than 1 Wh in calm air. A westerly favours B by 43 Wh and an easterly favours A by about 73 Wh. This example was selected to illustrate a switch. It is not representative of average energy savings. No measured vehicle energy was used.
