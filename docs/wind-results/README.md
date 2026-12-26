# Wind compression and route fidelity

The wind index estimates what fraction of the ambient wind reaches a road from each of 16 directions. These tests measure how well compressed data reproduces the original shelter model. No measured car journeys or roadside anemometer data were used. All results are for static scenarios.

## England build

[Aggregate measurements and SHA-256 checksums](england.json) · [Build instructions](../wind.md#build-the-full-graph-in-resumable-tiles)

The full graph run covered **22,413,202 eligible road spans**, 44,560,397 sample locations and 1,477 British National Grid squares. It used the same 15 m maximum spacing, 110 m radius, three LiDAR layers and OSM building model as the Leeds study. All 140,770 Leeds profiles matched the previous city build exactly before compression.

| Result | Balanced RVQ24 | Lossless |
| --- | ---: | ---: |
| On-disk size, decimal MB | 67.23 | 281.48 |
| Encode, seconds | 17.98 | 4.25 |
| Load and validate, seconds | 1.19 | 0.72 |
| Mean absolute exposure error, pp | 1.47 | 0 |
| 95th percentile error, pp | 4.00 | 0 |
| Maximum error, pp | 21.50 | 0 |

Errors compare the decoded file against the original table on supported sectors. The model was fitted to a sample of the same national index. The file preserved the missing-data mask exactly. Overall, 99.738% of span–direction pairs had coverage. Of the eligible spans, 22,352,613 were complete, 2,826 partial and 57,763 entirely unsupported. The fallback fraction still applies wherever directional data is unavailable.

On a Ryzen 7 H 255 with 12 workers, the tile pass took 20 minutes and 1 second. Assembly, encoding and verifying both files took another 52 seconds. Total wall time was about 27 minutes including input preparation and overlapping transfers to local SSD. The job used an optimised Névé Rust decoder for NVPK reads. The timings are single-run observations. Rebuilding on a different machine, snapshot or decoder version may change the results.

The national balanced index retained the example route switch. At 16 m/s, route A used approximately 73 Wh less in easterly wind, while route B used approximately 43 Wh less in westerly wind. The calm-air difference was under 1 Wh. These are model estimates on deliberately selected synthetic endpoints. The summary contains aggregate results only. The binary sidecars require the matching v1 graph and are separate from the published road tile bundles.

## Shipped profiles on Leeds

The [Leeds build](../wind.md#build-a-reusable-road-index) covered 140,770 spans and 266,643 unique 1 m sampling cells. It used the October 2026 England graph, 15 m maximum spacing, a 110 m radius, compact DTM, first-return DSM, vegetation and OSM building extrusions. The original v1 file was 2,036,997 bytes. The table below includes the shared decoder, metadata, graph binding, indices and compressed profiles.

| Profile | File bytes | Mean exposure error (pp) | 95th percentile (pp) | Mean absolute change in Wh at 16 m/s | Same winner out of 1,520 | Identical paths out of 378 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| micro · RVQ8 | 167,142 | 4.01 | 10 | 1.635 | 1,492 | 363 |
| compact · RVQ16 | 318,229 | 2.40 | 6 | 0.657 | 1,499 | 370 |
| **balanced · RVQ24** | **467,038** | **1.57** | **4** | **0.326** | **1,506** | **374** |
| precision · Fourier40 | 701,800 | 0.81 | 2 | 0.181 | 1,515 | 377 |
| lossless | 1,840,481 | 0 | 0 | 0 | 1,520 | 378 |

The codec fits the local file, sampling up to 131,072 fully supported rows. Exposure error is in percentage points of ambient wind speed over all supported sectors. For example, 1.57 pp at 16 m/s translates to 0.25 m/s of mean absolute speed difference. The 95th percentile alone does not capture outliers. The largest balanced error on a Leeds sector was 17 pp.

**Why balanced?** It reduced the v1 file by 77.1%, stayed below 0.4 Wh mean absolute energy change in the strong wind test and needs only three table lookups plus two vector additions to reconstruct a profile. Choose lossless when exact reproduction matters.

### Route tests

- **Fixed candidates.** Two synthetic Leeds suites used 40 and 100 randomly drawn east–west endpoint pairs in both travel directions (NumPy seeds 16 and 270). OSRM supplied snaps and journey times. Candidate searches used multiple time penalties, calm and opposing winds, with 10% and 15% time allowances respectively. The first suite included uniform and LiDAR-only searches. The second restricted search to metropolitan Leeds.
- **Eligibility.** Require at least 90% terrain support, at least 95% shelter support, less than 1% extreme terrain distance, less than 1 m of ferry travel and net elevation within 15 m of the reference. Compare energies at a common net elevation. This retained 95 cases with at least two choices, 261 candidates in total.
- **Re-ranking.** Re-score all 261 routes for 16 bearings at 6 and 16 m/s each. Each speed gives 4,176 route scores and 1,520 winner comparisons. At 6 m/s balanced changed four winners, with a 0.111 Wh mean absolute score change. At both speeds, all profiles kept every winner with an original lead of at least 5 Wh.
- **New graph searches.** The 189 nonempty cases in the second suite were searched again from scratch using the energy-only objective at 16 m/s from the east and west. Exact agreement requires the same ordered directed path. The four path changes for balanced included two with an absolute score change above 5 Wh and a maximum of 16.22 Wh, re-evaluated with the original shelter model. Search weights approximate the detailed scoring model, so differences can have either sign.

The synthetic examples share roads and endpoints. Small differences in agreement are sensitive to near ties. These figures do not establish energy savings or prediction accuracy against real trips.

## Earlier codec experiments

[All 29 configurations in CSV](prototypes.csv) · [Interactive comparison, download and open locally](prototypes.html)

The exploratory study held out 22,631 eastern spans, including roads crossing longitude −1.49°, and trained on 118,139 western spans. It reported profile error on the eastern holdout. Routing tests used both areas. The prototype files used a different container, Zstandard level 12, and a different training sample from the shipped format. Treat the two studies separately.

| Tested family | Variants in bits per span | Method |
| --- | --- | --- |
| Uniform | 32, 48, 64 | Independently quantise 16 exposure sectors |
| Simple Fourier | 15, 20, 25, 30, 40 | Mean and two sine/cosine pairs, equal bit widths |
| Adaptive Fourier | 8, 16, 24, 32, 40 | Fitted scalar quantisers with a greedy bit budget |
| PCA | 8, 16, 24, 32, 40 | Learned linear basis with fitted quantisers |
| Autoencoder | 8, 16, 24, 32, 40 | Quantisation-aware network trained on CPU for 65 epochs |
| Residual vector quantisation | 8, 16, 24, 32, 40 | One to five 256-entry dictionaries, 15 clustering iterations each |
| Lossless | 128 | Original sector bytes and delta-coded IDs |

At 24 bits, the neural decoder had 1,216 parameters. Its held-out mean error was 1.72 pp versus 1.76 for Fourier, 1.70 for PCA and 1.54 for RVQ. The five-coefficient Fourier approach lost narrow features. Increasing from two to four harmonics reduced unquantised error from 2.42 to 0.66 pp. The shipped precision profile spends 40 bits on the mean and five sine/cosine pairs.

Blank search columns indicate a configuration without a fresh graph search. Prototype decode times are the median of four complete reads, decompressions and profile reconstructions on an AMD Ryzen 7 H 255. Timings depend on the machine and other workloads.

## Reproduce the file comparison

Build a lossless reference using the [Leeds instructions](../wind.md#build-a-reusable-road-index) with `--profile lossless`. Then run the following from the source checkout. The command measures file sizes, reconstruction errors and timings for all shipped profiles. The route columns above come from separate experiments using the matching OSRM snapshot.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmark_wind.py data/england data/leeds-lossless.nrw
```

Add `--rust` with a local Rust toolchain for the experimental [RVQ assignment kernel](../../scripts/rvq_kernel.rs). This times only the choice of three codes per span using the same fitted dictionary. It excludes training, compilation, IPC, file packing, LiDAR processing and graph search. On the Leeds input, four-run medians during a national build were 233 ms for NumPy, 234 ms for generic Rust and 93 ms for Rust compiled with `-C target-cpu=native`. Direct squared distances and matrix-based distances selected different codes on one span. Mean exposure error differed by less than 0.00001 pp. The library uses NumPy for this step. The NVPK build dependency already uses Rust for LiDAR decoding.

Road data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. Contains Environment Agency information © Environment Agency copyright and/or database right 2022. All rights reserved. Licensed under the Open Government Licence v3.0.
