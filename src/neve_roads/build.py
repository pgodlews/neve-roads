"""Reproducible, offline graph construction."""

import hashlib
import json
from pathlib import Path

from . import source, terrain, topology


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(pbf, base):
    import osmium

    with osmium.io.Reader(str(pbf), osmium.osm.NOTHING) as reader:
        timestamp = reader.header().get("osmosis_replication_timestamp")
    return {
        "pbf_timestamp": timestamp,
        "pbf_sha256": digest(pbf),
        "osrm_sha256": {
            s: digest(f"{base}.{s}")
            for s in ("geometry", "nbg_nodes", "ebg_nodes", "ebg")
        },
    }


def verify(folder):
    for name, expected, size in terrain.manifest_for(folder)["files"]:
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete {name}")
        if len(expected) == 40:
            check = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
            check.update(path.read_bytes())
            got = check.hexdigest()
        else:
            got = digest(path)
        if got != expected:
            raise ValueError(f"Integrity check failed for {name}")


def build(
    pbf,
    osrm,
    dtm,
    work,
    output,
    *,
    grid=None,
    relation=58447,
    mask=None,
    step=5,
    workers=6,
    codec="delta",
    error_m=0.02,
):
    from pyproj import datadir

    pbf, osrm, dtm, work, output = map(Path, (pbf, osrm, dtm, work, output))
    if not 0.02 <= error_m <= 0.5:
        raise ValueError("Choose a height error from 0.02 to 0.5 metres")
    if grid:
        datadir.append_data_dir(str(grid))
    if output.resolve() == work.resolve():
        raise ValueError("Use separate work and output folders")
    if (output / "manifest.json").exists():
        raise FileExistsError("Choose a new output directory")
    print("Checking input integrity", flush=True)
    prov = provenance(pbf, osrm)
    prov.update(
        relation=None if mask else relation,
        mask_sha256=digest(mask) if mask else None,
        step_m=step,
        dtm_sha256=hashlib.sha256(
            json.dumps(terrain.manifest_for(dtm), sort_keys=True).encode()
        ).hexdigest(),
    )
    verify(dtm)
    stamp = work / "provenance.json"
    if stamp.exists():
        if (
            json.loads(stamp.read_text()) != prov
            or not (output / "offsets.npy").exists()
            or (output / "build-id").read_text() != digest(stamp)
        ):
            raise ValueError("Cannot resume with different inputs, work or output")
    else:
        for folder in (work, output):
            folder.mkdir(parents=True, exist_ok=True)
            if any(folder.iterdir()):
                raise ValueError(
                    "Use empty work and output directories for a new build"
                )
        source.metadata(str(pbf), work, relation, mask)
        topology.topology(osrm, work, output)
        topology.turns(osrm, output)
        terrain.plan(work, output, step)
        stamp.write_text(json.dumps(prov))
        (output / "build-id").write_text(digest(stamp))
    terrain.sample(dtm, work, workers)
    return terrain.finish(dtm, work, output, codec, error_m)
