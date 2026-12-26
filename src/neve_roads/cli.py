"""Névé Roads command line."""

import argparse
import json
from pathlib import Path

from . import Graph


def main():
    parser = argparse.ArgumentParser(prog="neve-roads")
    cmd = parser.add_subparsers(dest="command", required=True)
    build = cmd.add_parser(
        "build", help="Create a graph from matching OSRM and PBF inputs"
    )
    for key in ("pbf", "osrm", "dtm", "work", "output"):
        build.add_argument("--" + key, type=Path, required=True)
    build.add_argument(
        "--grid", type=Path, help="Directory containing the OSTN15 PROJ grid"
    )
    build.add_argument("--workers", type=int, default=6)
    build.add_argument("--step", type=float, default=5)
    build.add_argument("--relation", type=int, default=58447)
    build.add_argument("--mask", type=Path, help="Optional WGS84 GeoJSON polygon")
    build.add_argument("--codec", choices=["delta", "nvpk"], default="delta")
    build.add_argument(
        "--error-m",
        type=float,
        default=0.02,
        help="Profile encoding error in metres (0.02 to 0.5)",
    )
    export = cmd.add_parser("tile", help="Export spatial tiles from a delta graph")
    export.add_argument("graph", type=Path)
    export.add_argument("output", type=Path)
    get = cmd.add_parser("download", help="Download an offline graph bundle")
    get.add_argument("output", type=Path)
    get.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    get.add_argument("--directory", type=Path, help="Local tile catalog directory")
    info = cmd.add_parser("inspect", help="Show graph metadata")
    info.add_argument("graph", type=Path)
    route = cmd.add_parser(
        "route", help="Summarise every alternative in an OSRM response"
    )
    route.add_argument("graph", type=Path)
    route.add_argument("response", type=Path)
    route.add_argument(
        "--speed-kmh", type=float, help="Add a constant speed energy scenario"
    )
    eco = cmd.add_parser(
        "eco", help="Search from the endpoints of an annotated OSRM route"
    )
    eco.add_argument("graph", type=Path)
    eco.add_argument("osrm", type=Path, help="Matching .osrm base path")
    eco.add_argument("response", type=Path)
    eco.add_argument("--max-seconds", type=float, default=float("inf"))
    eco.add_argument("--jit", action="store_true", help="Accelerate search with Numba")
    eco.add_argument(
        "--wind",
        type=float,
        nargs=2,
        metavar=("EAST", "NORTH"),
        help="10 m wind components in m/s",
    )
    eco.add_argument(
        "--lidar",
        type=Path,
        help="Local profile directory with dtm, dsm_first and optional vom",
    )
    eco.add_argument("--grid", type=Path, help="OSTN15 PROJ grid directory")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "eco":
        from dataclasses import asdict

        from .energy import rank
        from .routing import Router, Snap
        from .timing import Timings

        if args["lidar"] and args["wind"] is None:
            parser.error("--lidar requires --wind EAST NORTH")
        reference = json.loads(args["response"].read_text())["routes"][0]
        legs = reference["legs"]
        coords = reference["geometry"]["coordinates"]
        with Graph(args["graph"]) as graph:
            start = Snap.from_pair(
                graph, *legs[0]["annotation"]["nodes"][:2], coords[0]
            )
            end = Snap.from_pair(
                graph, *legs[-1]["annotation"]["nodes"][-2:], coords[-1]
            )
            router = Router(
                graph, Timings.from_osrm(graph, args["osrm"]), jit=args["jit"]
            )
            routes = list(router.candidates(start, end))
            wind = None
            if args["wind"] is not None:
                from .wind import Wind, build_routes

                shelter = None
                if args["lidar"] and routes:
                    if args["grid"]:
                        from pyproj import datadir

                        datadir.append_data_dir(str(args["grid"]))
                    shelter = build_routes(args["lidar"], routes)
                wind = Wind(tuple(args["wind"]), shelter)
            result = {
                "routes": [
                    {**r, "energy": asdict(e), "comparable_kwh": kwh}
                    for kwh, e, r in rank(
                        graph,
                        routes,
                        wind=wind,
                        max_seconds=args["max_seconds"],
                    )
                ]
            }
    elif command == "build":
        from .build import build as run

        result = run(**args)
    elif command == "tile":
        from .tiling import export_tiles

        catalog = export_tiles(args["graph"], args["output"])
        result = {"tiles": len(catalog["tiles"]), "build": catalog["build"]}
    elif command == "download":
        from .tiles import download

        output = download(**args)
        result = {"path": str(output), "bytes": output.stat().st_size}
    elif command == "inspect":
        with Graph(args["graph"]) as graph:
            result = graph.metadata
    else:
        result = []
        with Graph(args["graph"]) as graph:
            for i, route in enumerate(
                json.loads(args["response"].read_text())["routes"]
            ):
                profile = graph.route(route)
                row = dict(alternative=i, **profile.summary())
                if args["speed_kmh"] is not None:
                    row.update(profile.energy(speed_kmh=args["speed_kmh"]))
                result.append(row)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
