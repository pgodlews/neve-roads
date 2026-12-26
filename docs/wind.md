# Directional wind shelter

The experimental wind model adjusts aerodynamic drag when scoring and ranking complete routes. Candidate generation uses the same static energy and time weights as before. Wind is off by default. A route can be scored with wind even if no surface height data is available.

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
