"""Measure profile storage on the same road samples for every codec and error setting."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neve_roads.codec import BLOCK, Profiles, encode
from neve_roads.terrain import assemble


def run(task):
    base, codec, cm = task
    heights = np.load(base / "raw.npy", mmap_mode="r")
    folder = base / f"{codec}-{cm}"
    folder.mkdir(exist_ok=True)
    t = time.monotonic()
    encode(folder, heights, codec, cm / 100)
    encoded = time.monotonic() - t
    reader = Profiles(folder, codec, cm / 100)
    worst = 0.0
    for i in range(0, len(heights), BLOCK):
        expected = heights[i : i + BLOCK]
        got = reader.read(i, i + len(expected))
        if not np.array_equal(np.isnan(expected), np.isnan(got)):
            raise ValueError("Missing mask changed")
        worst = max(
            worst,
            float(
                np.max(np.abs(got - expected), where=np.isfinite(expected), initial=0)
            ),
        )
    reader.close()
    if worst > cm / 100 + 0.0001:
        raise ValueError("Error bound exceeded")
    return (
        codec,
        cm,
        sum(p.stat().st_size for p in folder.iterdir()),
        round(encoded, 2),
        round(worst, 6),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dtm", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--nvpk", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    heights, _, _ = assemble(args.dtm, args.work)
    print("samples", len(heights), flush=True)
    np.save(args.output / "raw.npy", heights)
    codecs = ["delta", "nvpk"] if args.nvpk else ["delta"]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(
            run, [(args.output, c, e) for c in codecs for e in [2, 5, 10, 20, 50]]
        ):
            print(*result, flush=True)
