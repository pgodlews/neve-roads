# England graph and query model

The first graph uses the OSRM 26.4.1 car extract of the United Kingdom and the OSM England boundary, relation 58447. Each road span joins consecutive distinct OSM nodes on an OSRM geometry. The importer retains a span when either endpoint lies inside the polygon. This includes short border crossings and can include long ferry crossings. Distances below exclude ferries. Parallel carriageways and private or service segments retained by the routing profile count separately.

| Quantity | Verified value |
|---|---:|
| OSM nodes | 21,785,971 |
| Spans | 22,529,220 |
| One-way spans | 2,212,012 |
| OSRM geometries represented | 6,569,286 |
| Directed states with complete geometry | 12,560,107 |
| Turns between retained states | 22,442,824 |
| Non-ferry geometry | 491,368.595 km |
| Non-ferry geometry with every DTM sample | 490,471.938 km |
| Geometry accepted by default quality flags | 488,002.137 km |
| Compact DTM tiles used | 1,476 of 1,542 |
| Height positions including gaps | 131,985,968 |
| Finite heights | 131,749,098 |

These are lengths of the OSRM graph. They are unsuitable as estimates of official public-road mileage.

## Version 1

The portable directory contains a UTF-8 manifest and little-endian NumPy arrays. Memory mapping lets the reader use a subset without loading every road. The builder reads OSRM archives in place. Its adapter depends on [OSRM internals](https://github.com/Project-OSRM/osrm-backend/tree/v26.4.1/include) and rejects unknown fingerprints. Rebuild whenever the PBF, OSRM profile, extraction or source terrain changes.

| Arrays | Interpretation |
|---|---|
| `ids`, `coords` | Sorted uint64 OSM node IDs, signed longitude and latitude in millionths of a degree |
| `src`, `dst`, `length`, `geometry` | Dense endpoint indices, projected metres, original OSRM geometry ID per span |
| `directions`, `flags` | Bit 1 for forward travel, bit 2 for reverse travel in the direction mask. Quality bits given below |
| `key`, `order` | Sorted unsigned node-pair keys and corresponding span indices |
| `geometry_offsets` | Start and end span offsets for each original geometry |
| `state_ids`, `state_geometry` | Original OSRM directed state IDs, geometry IDs with bit 31 set for forward traversal |
| `turn_offsets`, `successors` | Compressed sparse row adjacency indexed by local directed state |
| `offsets` | Start and end height offsets for each span |

All offsets are half-open. OSRM states can repeat a geometry for turn restrictions via a way. The turn graph includes only whole geometries. Partial geometries can still be queried by node pair. Turn continuity was checked at build time. The graph supplies adjacency and elevation. The [experimental router](routing.md) imports static timing data separately from the matching OSRM extract. Snapping and live route selection remain external.

Heights are nearest-cell samples in the British National Grid, using OSTN15. Out-of-grid cross-border endpoints use a fallback projection for geometry. Ferry intervals get missing samples. The delta format stores at most 4,096 heights per checksummed Zstandard frame. The unsigned 16-bit code is the rounded value of `(metres + 200) / (2 * error_m)`. Code 65535 represents a gap. Each frame resets the accumulator to zero. Differences and prefix sums use modulo 65536 arithmetic. The block byte offsets live in `blocks.npy`. Native NVPK uses a padded row-major float32 grid and the same span offsets. Both encoders verify the decoded mask and maximum error before the manifest is written.

## Trust and gaps

Flags use bits 1 bridge, 2 tunnel, 4 covered, 8 ferry or shuttle, 16 nonzero layer, 32 ford, 64 suspect grade and 128 missing data. The layer flag alone is informational. A suspect span has an endpoint height difference greater than both 1.5 m and 30% of its length. Untagged structures and within-span spikes can escape this heuristic. Raw elevations represent bare ground.

Routes require aligned GeoJSON coordinates, node annotations and distances. Snapped ends are clipped to their positions on the original span. Stale coordinates, direction errors and missing spans introduce gaps. Statistics never bridge an unsupported interval. The default smoothing resamples each continuous run at up to five-metre spacing, applies a centred moving average with a nominal 30 m window and preserves both endpoints. Pass `window_m=0` for raw samples.

Validation included 24,500 node pairs across 12 English routes, including a multi-leg route and a tunnel. Every pair matched the graph. The two Scottish controls had zero coverage. A separate Bristol build using only ST57 reproduced all four Bristol alternatives from the national graph. See the [data notices](../README.md#development-and-licensing).
