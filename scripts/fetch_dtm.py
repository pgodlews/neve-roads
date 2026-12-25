"""Mirror one immutable release of the public England DTM. Resume by rerunning."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO = "pgodlews/neve-england-lidar-1m"
REVISION = "ded08488eb26eedf1bf614ec113d014f2a476f10"


def files(rev, layer):
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{rev}/{layer}"
    while url:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        for row in response.json():
            name = Path(row["path"]).name
            if re.fullmatch(r"[A-Z]{2}\d{2}\.nvpk", name):
                yield name, row.get("lfs", row)["oid"], row["size"]
        url = response.links.get("next", {}).get("url")


def new_digest(expected, size):
    if len(expected) == 40:
        return hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    return hashlib.sha256()


def download(root, item, folder):
    name, expected, size = item
    target = folder / name
    if target.exists() and target.stat().st_size == size:
        check = new_digest(expected, size)
        check.update(target.read_bytes())
        if check.hexdigest() == expected:
            return size
    temp = target.with_suffix(".partial")
    for retry in range(8):
        try:
            with requests.get(
                f"{root}/{name}", stream=True, timeout=(15, 90)
            ) as response:
                if response.status_code == 429:
                    time.sleep(int(response.headers.get("Retry-After", "305")))
                    continue
                response.raise_for_status()
                digest = new_digest(expected, size)
                with temp.open("wb") as stream:
                    for part in response.iter_content(512 * 1024):
                        stream.write(part)
                        digest.update(part)
                if digest.hexdigest() != expected or temp.stat().st_size != size:
                    raise ValueError("integrity check failed")
                temp.replace(target)
                return size
        except (requests.RequestException, ValueError) as err:
            print("retry", name, type(err).__name__, flush=True)
            time.sleep(min(2**retry, 60))
    raise RuntimeError(f"Unable to fetch {name}. Rerun to resume.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--revision", default=REVISION)
    cli.add_argument("--profile", choices=["compact", "standard"], default="compact")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--tiles", nargs="+", help="Only these BNG squares, e.g. ST57")
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    layer = args.profile + "/dtm"
    if args.revision == REVISION and args.profile == "compact":
        pinned = Path(__file__).resolve().parents[1] / "src/neve_roads/compact-dtm.json"
        listing = json.loads(pinned.read_text())["files"]
    else:
        listing = list(files(args.revision, layer))
    if args.tiles:
        wanted = set(args.tiles)
        listing = [row for row in listing if Path(row[0]).stem in wanted]
        if len(listing) != len(wanted):
            raise ValueError("Unknown BNG square")
    if not listing:
        raise ValueError("No packs found")
    manifest = {
        "repo": REPO,
        "revision": args.revision,
        "layer": layer,
        "files": listing,
    }
    (args.folder / "dtm.json").write_text(json.dumps(manifest, indent=2))
    print(len(listing), "packs", sum(x[2] for x in listing), "bytes", flush=True)
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{args.revision}/{layer}"
    start = time.monotonic()
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, size in enumerate(
            pool.map(lambda item: download(base, item, args.folder), listing), 1
        ):
            total += size
            if i % 25 == 0 or i == len(listing):
                print(
                    i,
                    "verified",
                    total,
                    "bytes",
                    round(total / 1e6 / (time.monotonic() - start), 1),
                    "MB/s",
                    flush=True,
                )
