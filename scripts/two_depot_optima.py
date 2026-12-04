"""Exact optimum of every layout, as tours and Qiskit bitstrings -> results/two_depot_optima.json

Reference answers for the QAOA runs: for each layout, every optimal plan (ties included), its
bitstring in Qiskit order (rightmost character = variables[0], as fleetopt.hamiltonian expects)
and opt_energy, the normalised energy E + offset of that plan (= optimum / max c). A QAOA shot
is optimal if its bitstring is in "bitstrings"; <H_C> can be compared against opt_energy.

The optimum comes from brute force over all (n+1)! plans; at 3 stops the QUBO's own brute-force
ground state is checked to be one of them.

Usage:
    python scripts/two_depot_optima.py                      # 3 stops, layouts 0-2 on the road network
    python scripts/two_depot_optima.py --dests 3 4 --layouts 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fleetopt.exact import brute_force_qubo  # noqa: E402
from fleetopt.hamiltonian import assignment_to_bitstring  # noqa: E402
from fleetopt.two_depot import (  # noqa: E402
    brute_force_plans, build_tour_qubo, encode_tour, layout_source, max_tour_cost, split_routes,
)

MAX_BRUTE_VARS = 16   # QUBO ground-state check only up to 3 stops
TOL = 1e-6            # seconds: plans this close to the optimum count as tied


def layout_optima(d: dict, dests: list) -> dict:
    mc = max_tour_cost(d, dests)
    Q, variables, offset, _ = build_tour_qubo(d, dests, A=1.0, B=1.0 / mc)   # notebook's QUBO
    plans = brute_force_plans(d, dests)
    best = plans[0][0]
    optimal = []
    for dist, tour in plans:
        if dist - best > TOL:
            break
        van1, van2 = split_routes(tour)
        optimal.append(dict(tour=tour, van1=van1, van2=van2,
                            bitstring=assignment_to_bitstring(encode_tour(tour), variables)))

    if len(variables) <= MAX_BRUTE_VARS:
        x, _ = brute_force_qubo(Q, variables)
        ground = assignment_to_bitstring(x, variables)
        assert ground in {o["bitstring"] for o in optimal}, "QUBO ground state is not an optimal plan"

    return dict(stops=dests, variables=[list(v) for v in variables], optimum_s=best, max_c=mc,
                opt_energy=best / mc, offset=offset, second_best_s=plans[len(optimal)][0],
                n_optimal=len(optimal), bitstrings=[o["bitstring"] for o in optimal], optimal=optimal)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dests", nargs="+", type=int, default=[3])
    ap.add_argument("--layouts", type=int, default=3)
    ap.add_argument("--source", choices=["sumo", "random"], default="sumo")
    ap.add_argument("--net", default=None, help="SUMO .net.xml.gz (default: SUMO_GEN_SCENARIO)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "two_depot_optima.json"))
    args = ap.parse_args()
    make_layout = layout_source(args.source, args.net)

    layouts = []
    for n in args.dests:
        for seed in range(args.layouts):
            d, dests = make_layout(seed, n)
            entry = dict(source=args.source, dests=n, seed=seed, **layout_optima(d, dests))
            layouts.append(entry)
            tie = f"  ({entry['n_optimal']} tied optima)" if entry["n_optimal"] > 1 else ""
            print(f"{n} stops, layout {seed}: {entry['optimum_s']:.1f} s  "
                  f"opt_energy {entry['opt_energy']:.6f}  {' / '.join(entry['bitstrings'])}{tie}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(qubo="build_tour_qubo(d, stops, A=1.0, B=1/max_c)",
                       bit_order="Qiskit little-endian: rightmost character is variables[0]",
                       layouts=layouts), f, indent=2)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
