import hashlib
import json

import numpy as np
import pytest

from neve_roads.build import verify
from neve_roads.source import FERRY
from neve_roads.terrain import plan, read
from neve_roads.topology import member, turns


def test_tile_plan_boundary_orientation_and_ferry(tmp_path):
    for name, value in {
        "src": [0, 1],
        "dst": [1, 2],
        "length": [10.0, 15.0],
        "flags": [0, FERRY],
        "xy": [[359995.5, 170000.5], [360005.5, 170000.5], [360020.5, 170000.5]],
    }.items():
        np.save(tmp_path / f"{name}.npy", np.asarray(value))
    plan(tmp_path, tmp_path)
    assert read(tmp_path, "offsets").tolist() == [0, 3, 5]
    assert read(tmp_path, "tile").tolist() == [3517, 3617, 3617, 65535, 65535]
    assert read(tmp_path, "cell")[:3].tolist() == [99999995, 99990000, 99990005]


def test_integrity(tmp_path):
    file = tmp_path / "ST57.nvpk"
    file.write_bytes(b"abc")
    manifest = {"files": [[file.name, hashlib.sha256(b"abc").hexdigest(), 3]]}
    (tmp_path / "dtm.json").write_text(json.dumps(manifest))
    verify(tmp_path)
    file.write_bytes(b"def")
    with pytest.raises(ValueError, match="Integrity"):
        verify(tmp_path)


def test_archive_and_turn_graph(tmp_path):
    import io
    import tarfile

    def archive(suffix, data, version=b"OSRN\x1a\x04\x018"):
        with tarfile.open(tmp_path / f"demo.osrm.{suffix}", "w") as f:
            items = {"osrm_fingerprint.meta": version}
            for k, v in data.items():
                items["/common/" + k] = np.array(v, "<u4").tobytes()
            for name, b in items.items():
                info = tarfile.TarInfo(name)
                info.size = len(b)
                f.addfile(info, io.BytesIO(b))

    base = tmp_path / "demo.osrm"
    archive(
        "geometry",
        {
            "segment_data/index": [0, 4, 6, 10],
            "segment_data/nodes": [0, 1, 1, 2, 2, 3, 3, 4, 4, 5],
        },
    )
    # Two distinct turn states use the same geometry. The last geometry is cut by the boundary.
    archive(
        "ebg_nodes",
        {
            "ebg_node_data/nodes": [
                [1 << 31, 0, 0],
                [(1 << 31) | 1, 0, 0],
                [(1 << 31) | 1, 0, 0],
                [(1 << 31) | 2, 0, 0],
            ]
        },
    )
    archive(
        "ebg",
        {
            "edge_based_edge_list": [
                [0, 1, 0, 0, 0, 1 << 30],
                [0, 2, 0, 0, 0, 1 << 30],
                [1, 3, 0, 0, 0, 1 << 30],
            ]
        },
    )
    for name, value in {
        "geometry": [0, 0, 1, 2],
        "src": [0, 1, 2, 3],
        "dst": [1, 2, 3, 4],
    }.items():
        np.save(tmp_path / f"{name}.npy", np.array(value, "u4"))
    turns(base, tmp_path)
    assert read(tmp_path, "state_ids").tolist() == [0, 1, 2]
    assert read(tmp_path, "successors").tolist() == [1, 2]
    assert read(tmp_path, "turn_offsets").tolist() == [0, 2, 2, 2]
    archive("geometry", {}, b"older")
    with pytest.raises(ValueError, match="26.4.1"):
        member(base, "geometry", "segment_data/index")
