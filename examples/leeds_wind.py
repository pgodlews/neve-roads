"""Reproduce the two-wind comparison on synthetic endpoints in Leeds."""

import argparse

from neve_roads import Graph
from neve_roads.energy import rank
from neve_roads.road_wind import RoadShelter
from neve_roads.routing import Router, Snap
from neve_roads.timing import Timings
from neve_roads.wind import Wind


def compare(graph, times, shelter):
    start = Snap.from_pair(graph, 403097302, 401770091, [-1.629796, 53.761235])
    end = Snap.from_pair(graph, 6652345042, 6652345041, [-1.474173, 53.818036])
    winds = [Wind.from_bearing(16, angle, shelter=shelter) for angle in (90, 270)]
    winners = []
    for wind in winds:
        router = Router(graph, times, wind=wind, jit=True)
        choices = router.candidates(start, end, include_calm=True)
        best = next(rank(graph, choices, wind=wind, max_seconds=1521), None)
        if best is None:
            raise ValueError("No qualifying candidate for these endpoints")
        winners.append(best[2])
    # Use a common height reference across both paths for every wind.
    if winners[0] == winners[1]:
        print("Both searches returned the same route.")
        winners.pop()
    for name, wind in zip(("Calm", "East", "West"), [None, *winds]):
        for kwh, estimate, path in rank(graph, winners, wind=wind):
            label = "AB"[winners.index(path)]
            print(
                f"{name:4} {label} {estimate.distance_m / 1000:.3f} km "
                f"{estimate.seconds:.1f} s {kwh:.4f} kWh"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph")
    parser.add_argument("osrm")
    parser.add_argument("index")
    args = parser.parse_args()
    with Graph(args.graph) as graph:
        compare(
            graph,
            Timings.from_osrm(graph, args.osrm),
            RoadShelter.load(graph, args.index),
        )
