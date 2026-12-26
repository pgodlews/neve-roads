# Search the graph for lower-energy routes

The experimental router runs Dijkstra search on Névé Roads’ directed turn graph. It generates candidates at several prices for travel time and ranks them with a moving-speed battery model. No OSRM server is queried. Treat the results as offline research estimates. Check access, traffic and road conditions independently before driving.

## Run the Leeds example

Use a [v1 build directory](../README.md#build-a-graph) and its original OSRM 26.4.1 car extract, including the turn duration and weight penalty files. The portable tiles lack timings. A public example supplies the snapped endpoints. Its intermediate roads are ignored. Use a single origin and destination without stops.

```sh
python -m pip install . numba
curl -fL https://huggingface.co/datasets/pgodlews/neve-roads-england/resolve/main/examples/leeds-route.json -o leeds-route.json
neve-roads eco data/england data/united-kingdom-latest.osrm leeds-route.json --jit --max-seconds 1100 > candidates.json
```

Numba is optional. Omit both `numba` and `--jit` for small graphs. The first call loads the source timing tables, checks geometry and topology hashes, validates turn alignment and compares reconstructed travel times to every retained transition. Keep the router alive to reuse this work. Budget several GB of RAM for England.

The output has a `routes` array sorted by `comparable_kwh`. Each route includes full coordinates, a single leg with node, distance and moving-time annotations, and an `energy` estimate. The empty array means no suitable candidate was found. On the October 2026 England build the example yields two candidates, 8.77 km at 1.342 kWh and 8.90 km at 1.352 kWh. That small gap is well within modelling uncertainty.

See [directional wind shelter](wind.md) for wind-aware search and scoring using LiDAR and OSM building footprints.

## Reuse the router

```python
import json
from pathlib import Path

from neve_roads import Graph
from neve_roads.energy import rank
from neve_roads.routing import Router, Snap, Vehicle
from neve_roads.timing import Timings

reference = json.loads(Path("leeds-route.json").read_text())["routes"][0]
nodes = reference["legs"][0]["annotation"]["nodes"]
points = reference["geometry"]["coordinates"]
with Graph("data/england") as graph:
    times = Timings.from_osrm(graph, "data/united-kingdom-latest.osrm")
    car = Vehicle(mass_kg=1850, aux_kw=1.2)
    router = Router(graph, times, car, jit=True)
    start = Snap.from_pair(graph, *nodes[:2], points[0])
    end = Snap.from_pair(graph, *nodes[-2:], points[-1])
    candidates = router.candidates(start, end)
    for kwh, estimate, route in rank(graph, candidates, car, max_seconds=1100):
        print(kwh, estimate.seconds, estimate.coverage)
```

Alternatively use `Snap(span_index, fraction)` with a fraction from the stored source node towards the destination. Both available directions are considered. At junctions the specified span determines the available initial and final states. Use one router per worker. For a graph with custom costs, supply `Timings(seconds, delay, turns)` in seconds. Moving time and end-of-span delay arrays each have two rows, forward and reverse, in original span order. Turn times align with `graph.successors`. Infinity blocks a turn.

## What the search minimises

* Each directed span uses rolling resistance, aerodynamic drag, endpoint height change and auxiliary power. For wheel work W and gravitational energy H, the search uses battery work minus H × (1/efficiency + regen)/2, plus auxiliary energy. Subtracting this potential keeps costs nonnegative and changes every complete route by the same amount when heights agree and coverage is complete. Untrusted slopes count as flat. Partial state costs are prorated by distance during search.
* The search retains via-way state copies, blocks ferries and fords, and skips maximum-weight restricted-entry turns in the standard car extract. It retains static turn and vertex delays. It does not enforce every routing preference, conditional restriction or private access rule. A restricted destination can be unreachable.
* The default extra time prices are 0, 0.1, 0.25, 0.5, 1, 2, 4, 10 and 1,000 Wh/s. Pass `penalties=(0.,)` for energy alone. Set `terrain=False` on the router for a flat search with the same final terrain evaluation. The finite sweep can miss feasible paths under a hard time budget. There is no global optimality guarantee for the final model.
* Final scoring clips endpoints, samples the smoothed profile at up to 5 m spacing, smooths annotated speeds over 13 samples, enforces 1.3 m/s² acceleration and 1.6 m/s² braking, and includes changes in kinetic energy. The vehicle starts and ends at rest. Defaults are 1,850 kg, rolling coefficient 0.010, drag area 0.51 m², air density 1.225 kg/m³, drive efficiency 90%, regeneration 65% capped at 50 kW and auxiliary load 1.2 kW. Unsupported slopes count as flat, with coverage reported separately.
* `rank` filters by time, 90% minimum coverage, ferries and extreme slopes. It uses the first eligible path as a net-height reference and corrects residual differences using the same potential term. It excludes differences of 15 m or more. Raw `energy.kwh` is uncorrected. Give `rank` routes with common endpoints and duration annotations. For comparison with an observed route, include the reference first. Add any minimum saving, road overlap and detour rules appropriate to the study separately.

The timing reader follows the version-specific [packed geometry](https://github.com/Project-OSRM/osrm-backend/blob/v26.4.1/include/extractor/segment_data_container.hpp) and [car profile](https://github.com/Project-OSRM/osrm-backend/blob/v26.4.1/profiles/car.lua). It expects unmodified files from the same extract. The v1 manifest does not hash the separate penalty files. Other profile settings or updates can invalidate the assumptions.
