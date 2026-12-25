# How much precision does a road profile need?

The England build uses the **compact ±2 cm input** and a separate **±2 cm output** quantisation step. Both bounds apply to individual stored heights. Their worst-case combined deviation from the original terrain raster is 4 cm. The [Environment Agency dataset card](https://huggingface.co/datasets/pgodlews/neve-england-lidar-1m) reports a ground survey RMSE of 15 cm. Ground survey error, raster alignment, road position, missing data and actual deck height are separate sources of uncertainty.

## Results

The table compares the same routes with the **standard ±5 mm DTM** sampled at the identical cells. The first row isolates the effect of using the compact input without further compression. The others use indexed delta streams. Profile sizes include block offsets and exclude topology and per-span offsets shared by every codec. MB are decimal.

| Additional bound | England profiles | P95 ascent error (m/km) | Grade RMSE (percentage points) | P95 energy error (Wh/km) |
|---|---:|---:|---:|---:|
| Compact input only, float32 | 527.94 MB | 0.0083 | 0.0394 | 0.0393 |
| ±2 cm | 90.27 MB | 0.0135 | 0.0556 | 0.0495 |
| ±5 cm | 64.98 MB | 0.0266 | 0.1064 | 0.1127 |
| ±10 cm | 50.21 MB | 0.0434 | 0.2040 | 0.2008 |
| ±20 cm | 38.69 MB | 0.1124 | 0.4183 | 0.5007 |
| ±50 cm | 26.83 MB | 0.2086 | 1.0600 | 4.3126 |

Native Névé NVPK also passed full round-trip verification. Its 16 × 256 chunks used 109.09 MB at ±2 cm and 88.57 MB at ±5 cm. The route figures above apply to delta output only.

**Recommendation.** Keep ±2 cm for grade analysis. For a smaller profile download, ±10 cm saves 44% of the profile bytes. That saves just 2.7% of the full 1.48 GB graph. At ±50 cm the steps in the reconstructed heights materially affect the energy calculation.

## Method

The deterministic benchmark queries OSRM at four offsets from each of 12 English locations. Of 48 requests, 46 had a route with at least 90% supported distance. The retained 91 alternatives covered 1,526 km in total with 1,491 km modelled. They touched 291,373 distinct sample positions in 78 reference tiles. The routes overlap and are a convenience sample. They do not measure prediction accuracy against vehicle telemetry.

The comparison keeps geometry, validity flags, smoothing, speed and vehicle parameters fixed. It reports the 95th percentile of absolute route differences divided by the modelled kilometres on each route. Grade RMSE pools the smoothed intervals. Among 26 journeys with multiple qualifying alternatives, all tested precisions retained the lowest-energy route. This compares the winner only. Near ties or different speeds could give different results.

The energy scenario assumes 50 km/h, 2,000 kg, drag area 0.58 m², rolling resistance coefficient 0.01, 90% drive efficiency, 65% regeneration efficiency, a 50 kW recovery cap and 600 W auxiliary load. Each interval sums gravity, rolling resistance and aerodynamic work before applying efficiency and adding auxiliary power. For ranking only, the script assumes a flat road on missing intervals. The library itself returns energy for supported distance only. This model omits acceleration, traffic, wind, temperature and battery state. It cannot infer long-term battery fade.

## Repeat the experiment

Retain the build work directory. Use the same OSRM graph and a local mirror of the standard DTM layer. The storage script needs a fresh output directory and writes the uncompressed stream for the route comparison. Use `--nvpk` to run a second codec across all bounds. Only the routing benchmark sends requests, all to your selected instance using the fixed public coordinates in the script.

```sh
python scripts/benchmark_storage.py data/compact work/england work/bench --workers 4
python scripts/benchmark_routes.py data/england work/england data/standard work/bench --osrm-url http://localhost:5000
```

Source data came from the Geofabrik United Kingdom PBF dated 2026-10-08 20:21 UTC and Névé revision `ded08488eb26eedf1bf614ec113d014f2a476f10`. The PBF SHA-256 was `7857cd61315982a4561b5775222d824892c29625a93ff9b68fc1c0ac4f5f1424`. Later extracts and car profiles can change the routes, tile coverage and graph totals. See the [data notices](../README.md#development-and-licensing).
