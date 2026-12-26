"""Névé Roads command line."""

import argparse
import json
from pathlib import Path

from . import Graph, wind_codec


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
    wind_input = eco.add_mutually_exclusive_group()
    wind_input.add_argument(
        "--wind-from",
        nargs=2,
        type=float,
        metavar=("BEARING", "SPEED"),
        help="Wind from degrees clockwise from north, m/s at 10 m",
    )
    wind_input.add_argument(
        "--wind",
        type=float,
        nargs=2,
        metavar=("EAST", "NORTH"),
        help="10 m wind components in m/s",
    )
    sources = eco.add_mutually_exclusive_group()
    sources.add_argument(
        "--road-shelter",
        type=Path,
        help="Precomputed road shelter for wind search and scoring",
    )
    sources.add_argument(
        "--lidar",
        type=Path,
        help="Local profile directory with dtm, dsm_first and optional vom",
    )
    eco.add_argument("--grid", type=Path, help="OSTN15 PROJ grid directory")
    prepare = cmd.add_parser(
        "shelter",
        help="Build directional wind shelter for a rectangle or the whole graph",
    )
    prepare.add_argument("graph", type=Path)
    prepare.add_argument("output", type=Path)
    extent = prepare.add_mutually_exclusive_group(required=True)
    extent.add_argument(
        "--work",
        type=Path,
        help="Build the whole graph in a dedicated resumable directory",
    )
    extent.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    prepare.add_argument("--lidar", type=Path, required=True)
    prepare.add_argument(
        "--osm", type=Path, help="Local building extract including a margin"
    )
    prepare.add_argument("--grid", type=Path)
    prepare.add_argument("--radius", type=float, default=110)
    prepare.add_argument("--spacing", type=float, default=15)
    prepare.add_argument("--workers", type=int, default=1)
    repack = cmd.add_parser(
        "compress-wind", help="Repack an existing lossless wind index without LiDAR"
    )
    repack.add_argument("graph", type=Path)
    repack.add_argument("source", type=Path)
    repack.add_argument("output", type=Path)
    for sub in (prepare, repack):
        sub.add_argument(
            "--profile",
            choices=wind_codec.PROFILES,
            default=wind_codec.DEFAULT,
            help="Wind encoding (default: balanced, RVQ24)",
        )
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command in ("eco", "shelter") and args["grid"]:
        from pyproj import datadir

        datadir.append_data_dir(str(args["grid"]))
    if command == "compress-wind":
        from .road_wind import RoadShelter

        if args["source"].resolve() == args["output"].resolve():
            parser.error("Use a separate output file")
        with Graph(args["graph"]) as graph:
            table = RoadShelter.load(graph, args["source"])
            if table.profile != "lossless":
                parser.error("Repack from the original lossless index")
            table.save(args["output"], profile=args["profile"])
            result = {
                **table.metadata,
                "profile": args["profile"],
                "bytes": args["output"].stat().st_size,
            }
    elif command == "shelter":
        from .road_wind import build_road_shelter
        from .wind_tiles import build_country

        with Graph(args["graph"]) as graph:
            builder = build_country if args["work"] else build_road_shelter
            table = builder(
                graph,
                args["lidar"],
                args["work"] or args["bbox"],
                osm=args["osm"],
                radius=args["radius"],
                spacing=args["spacing"],
                workers=args["workers"],
            )
            table.save(args["output"], profile=args["profile"])
            result = {
                **table.metadata,
                "profile": args["profile"],
                "bytes": args["output"].stat().st_size,
            }
    elif command == "eco":
        from dataclasses import asdict

        from .energy import rank
        from .road_wind import RoadShelter
        from .routing import Router, Snap
        from .timing import Timings
        from .wind import Wind, build_routes

        if args["wind_from"] is not None:
            direction, speed = args["wind_from"]
            args["wind"] = Wind.from_bearing(speed, direction).velocity
        if (args["lidar"] or args["road_shelter"]) and args["wind"] is None:
            parser.error("Provide --wind EAST NORTH or --wind-from BEARING SPEED")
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
            wind = None
            if args["wind"] is not None:
                table = (
                    RoadShelter.load(graph, args["road_shelter"])
                    if args["road_shelter"]
                    else None
                )
                wind = Wind(tuple(args["wind"]), table)
            router = Router(
                graph,
                Timings.from_osrm(graph, args["osrm"]),
                jit=args["jit"],
                wind=wind,
            )
            routes = list(router.candidates(start, end, include_calm=True))
            if args["lidar"] and routes:
                wind = Wind(wind.velocity, build_routes(args["lidar"], routes))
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
