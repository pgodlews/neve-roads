"""Measure shipped wind profiles and, optionally, the experimental Rust kernel."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from neve_roads import Graph, wind_codec
from neve_roads.road_wind import RoadShelter


def _measure(raw, profile, dest):
    start = perf_counter()
    raw.save(dest, profile=profile)
    encoded = perf_counter()
    decoded = RoadShelter.load(raw.graph, dest)
    loaded = perf_counter()
    np.testing.assert_array_equal(raw.index.keys, decoded.index.keys)
    hist = np.zeros(256, dtype="i8")
    for start_row in range(0, len(raw.index.keys), 65536):
        sl = slice(start_row, start_row + 65536)
        a, b = raw.index.table[sl], decoded.index.table[sl]
        np.testing.assert_array_equal(a == 255, b == 255)
        errors = np.abs(a.astype("i2") - b)
        hist += np.bincount(errors[a != 255], minlength=256)
    if not hist.sum():
        raise ValueError("No supported sectors")
    return {
        "bytes": dest.stat().st_size,
        "encode_s": encoded - start,
        "load_s": loaded - encoded,
        "mae_pp": float(np.average(np.arange(256), weights=hist) / 2),
        "p95_pp": float(hist.cumsum().searchsorted(hist.sum() * 0.95)) / 2,
    }


def _kernel(table, folder):
    rows = table[(table.min(1) >= 30) & (table.max(1) <= 150)]
    if not 256 <= len(rows) <= 500000:
        raise ValueError("Use a city extract with 256 to 500,000 supported spans")
    book, _ = wind_codec._fit(rows, "balanced")
    timings = []
    for _ in range(4):
        t = perf_counter()
        codes = np.concatenate(
            [
                wind_codec._encode(block, "balanced", book)
                for block in np.array_split(rows, 3)
            ]
        )
        timings.append(perf_counter() - t)
    result = {"numpy_s": median(timings)}
    src = Path(__file__).with_name("rvq_kernel.rs")
    payload = book.astype("<f4").tobytes() + rows.tobytes()
    for mode, flags in [("generic", []), ("native", ["-C", "target-cpu=native"])]:
        path = folder / mode
        subprocess.run(
            ["rustc", "--edition", "2021", "-O", *flags, str(src), "-o", str(path)],
            check=True,
        )
        run = subprocess.run(
            [str(path)], input=payload, capture_output=True, check=True
        )
        rust = np.frombuffer(run.stdout, dtype="u1").reshape(-1, 3)
        table = wind_codec._decode(rust, "balanced", book)
        result[mode] = {
            "seconds": median(map(float, run.stderr.split())),
            "changed_codes": int(np.any(rust != codes, axis=1).sum()),
            "mae_pp": float(np.abs(rows.astype(float) - table).mean() / 2),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument(
        "--rust",
        action="store_true",
        help="Compile and time both Rust kernels on a city extract",
    )
    args = parser.parse_args()
    with Graph(args.graph) as graph, tempfile.TemporaryDirectory() as work:
        source = RoadShelter.load(graph, args.index)
        if source.profile != "lossless":
            parser.error("Use a lossless reference")
        folder = Path(work)
        result = {
            p: _measure(source, p, folder / "sample.nrw") for p in wind_codec.PROFILES
        }
        if args.rust:
            result["kernel"] = _kernel(source.index.table, folder)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
