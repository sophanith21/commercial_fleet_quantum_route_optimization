
import json
import sys
import argparse
import heapq
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fleetopt.hamiltonian import bitstring_to_assignment
from fleetopt.two_depot import decode_tour, split_routes, tour_variables


# ============================================================
# CONFIGURATION
# ============================================================

# Default bitstring: Ideal QAOA
DEFAULT_BITSTRING = "1000001000010100"

DESTINATIONS = ["A", "B", "C"]

OUTPUT_FILE = Path("results/sumo_route_input.json")
OUTPUT_ROUTES_FILE = Path("SUMO_GEN_SCENARIO/qaoa_fleet.rou.xml")


# ============================================================
# QUBO VARIABLE ORDER
# ============================================================

def create_variables():
    return tour_variables(DESTINATIONS)


# ============================================================
# TOUR DECODING
# ============================================================

# ============================================================
# PREPARE SUMO INPUT
# ============================================================

def prepare_sumo_data(bitstring):

    variables = create_variables()

    # Step 1: Decode bitstring.
    assignment = bitstring_to_assignment(
        bitstring,
        variables
    )

    # Step 2: Validate QUBO constraints.
    tour = decode_tour(assignment)

    if tour is None:
        raise ValueError(
            "Invalid bitstring: it does not represent "
            "a valid tour permutation."
        )

    # Step 3: Split into two vehicle routes.
    van1_route, van2_route = split_routes(tour)

    # Step 4: Identify active QUBO variables.
    active_variables = [
        {
            "node": node,
            "position": position
        }
        for (node, position), value in assignment.items()
        if value == 1
    ]

    # Step 5: Prepare structured output.
    sumo_data = {
        "bitstring": bitstring,

        "variable_order": [
            {
                "index": index,
                "node": node,
                "position": position
            }
            for index, (node, position) in enumerate(variables)
        ],

        "active_variables": active_variables,

        "tour": tour,

        "vehicles": {
            "van_1": {
                "vehicle_id": "van_1",
                "route": van1_route,
                "start_depot": "D1",
                "stops": van1_route[1:-1],
                "end_depot": "D1"
            },

            "van_2": {
                "vehicle_id": "van_2",
                "route": van2_route,
                "start_depot": "D2",
                "stops": van2_route[1:-1],
                "end_depot": "D2"
            }
        }
    }

    return sumo_data


def route_edge_ids(net, waypoint_nodes):
    """Find a shortest-time route through ordered junctions using legal SUMO turns."""
    if len(waypoint_nodes) < 2:
        return []

    edges = {}
    edges_from = {}
    for edge in net.getEdges():
        if edge.isSpecial() or not edge.allows("delivery") or edge.getSpeed() <= 0:
            continue
        edge_id = edge.getID()
        edges[edge_id] = edge
        edges_from.setdefault(edge.getFromNode().getID(), []).append(edge)

    outgoing = {
        edge_id: [
            next_edge
            for next_edge in edge.getOutgoing()
            if next_edge.getID() in edges
        ]
        for edge_id, edge in edges.items()
    }

    def advance_waypoints(edge, next_waypoint):
        while (
            next_waypoint < len(waypoint_nodes)
            and edge.getToNode().getID() == waypoint_nodes[next_waypoint]
        ):
            next_waypoint += 1
        return next_waypoint

    distances = {}
    previous = {}
    queue = []

    for edge in edges_from.get(waypoint_nodes[0], []):
        state = (edge.getID(), advance_waypoints(edge, 1))
        cost = edge.getLength() / edge.getSpeed()
        if cost < distances.get(state, float("inf")):
            distances[state] = cost
            previous[state] = None
            heapq.heappush(queue, (cost, state))

    destination = None
    while queue:
        cost, state = heapq.heappop(queue)
        if cost != distances.get(state):
            continue

        edge_id, next_waypoint = state
        if next_waypoint == len(waypoint_nodes):
            destination = state
            break

        for next_edge in outgoing[edge_id]:
            next_state = (
                next_edge.getID(),
                advance_waypoints(next_edge, next_waypoint),
            )
            next_cost = cost + next_edge.getLength() / next_edge.getSpeed()
            if next_cost < distances.get(next_state, float("inf")):
                distances[next_state] = next_cost
                previous[next_state] = state
                heapq.heappush(queue, (next_cost, next_state))

    if destination is None:
        raise ValueError(
            "No SUMO-valid route connects the ordered junctions: "
            + " -> ".join(waypoint_nodes)
        )

    route = []
    state = destination
    while state is not None:
        route.append(state[0])
        state = previous[state]
    route.reverse()
    return route


def prepare_sumo_route_xml(results, net_path):
    """Build a SUMO routes XML file for each labeled bitstring."""
    from fleetopt.problem import load_road_graph
    from fleetopt.two_depot import notebook_layout
    import sumolib

    G = load_road_graph(str(net_path))
    _, _, named_nodes = notebook_layout(G)
    net = sumolib.net.readNet(str(net_path))

    root = ET.Element("routes")
    ET.SubElement(
        root,
        "vType",
        {"id": "qaoa_van", "vClass": "delivery", "color": "1,0,0"},
    )

    for label, data in results.items():
        for van_name in ("van_1", "van_2"):
            vehicle_data = data["vehicles"][van_name]
            route_names = vehicle_data["route"]
            if len(route_names) < 3:
                continue

            waypoint_nodes = [named_nodes[name] for name in route_names]
            edge_ids = route_edge_ids(net, waypoint_nodes)

            if not edge_ids:
                continue

            vehicle_id = f"{label}_{vehicle_data['vehicle_id']}"
            vehicle = ET.SubElement(
                root,
                "vehicle",
                {"id": vehicle_id, "type": "qaoa_van", "depart": "0"},
            )
            ET.SubElement(vehicle, "route", {"edges": " ".join(edge_ids)})

    ET.indent(root, space="    ")
    return root


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert one or two QAOA bitstrings into named and SUMO routes."
    )
    parser.add_argument("bitstring", nargs="?", help="One 16-bit result")
    parser.add_argument("--ideal", help="Ideal benchmark bitstring")
    parser.add_argument("--noisy", help="Noisy benchmark bitstring")
    parser.add_argument("--json", dest="json_output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--rou", dest="rou_output", type=Path, default=OUTPUT_ROUTES_FILE)
    parser.add_argument(
        "--net",
        type=Path,
        default=Path("SUMO_GEN_SCENARIO/osm.net.xml.gz"),
    )
    args = parser.parse_args()

    if args.ideal or args.noisy:
        labeled = {}
        if args.ideal:
            labeled["ideal"] = args.ideal
        if args.noisy:
            labeled["noisy"] = args.noisy
    else:
        labeled = {"result": args.bitstring or DEFAULT_BITSTRING}

    print("\n" + "=" * 60)
    print("QAOA BITSTRING TO SUMO ROUTE CONVERTER")
    print("=" * 60)

    prepared = {}
    for label, bitstring in labeled.items():
        try:
            data = prepare_sumo_data(bitstring)
        except ValueError as error:
            print(f"\nERROR ({label}): {error}")
            continue

        prepared[label] = data
        print(f"\n{label.upper()} bitstring: {data['bitstring']}")
        print("  Decoded tour: " + " -> ".join(data["tour"]))
        for vehicle in data["vehicles"].values():
            print(
                f"  {vehicle['vehicle_id']}: "
                + " -> ".join(vehicle["route"])
            )

    if not prepared:
        raise SystemExit(1)

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    if len(prepared) == 1:
        json_data = next(iter(prepared.values()))
    else:
        json_data = prepared
    with open(args.json_output, "w", encoding="utf-8") as file:
        json.dump(json_data, file, indent=4)

    try:
        route_root = prepare_sumo_route_xml(prepared, args.net)
        args.rou_output.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(route_root).write(
            args.rou_output,
            encoding="utf-8",
            xml_declaration=True,
        )
        routes_message = str(args.rou_output)
    except (ImportError, ModuleNotFoundError) as error:
        routes_message = f"not generated (missing dependency: {error})"

    print("\n" + "-" * 60)
    print(f"SUMO JSON input saved to: {args.json_output}")
    print(f"SUMO route XML saved to: {routes_message}")
    print("-" * 60)


if __name__ == "__main__":
    main()
