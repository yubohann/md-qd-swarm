"""Create a visual-review-only route sheet from rendered, readable route seeds.

HM3D scans can contain holes outside the usable indoor reconstruction.  This
tool lets a reviewer retain only route seeds that passed a real FPV smoke
recording.  It never claims that visual readability is collision admission,
policy behaviour, target coverage, or multi-agent coordination evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--route-indices", type=int, nargs="+", required=True)
    parser.add_argument("--reverse-indices", type=int, nargs="*", default=[])
    parser.add_argument(
        "--prefix-points",
        type=int,
        help=(
            "retain this many leading waypoints from every selected route after the "
            "FPV smoke review; omitted retains full routes"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.source.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    routes = payload.get("routes_w_m")
    if not isinstance(routes, list) or not routes:
        raise ValueError("source route sheet has no routes_w_m")
    if any(index < 0 or index >= len(routes) for index in args.route_indices):
        raise ValueError("a requested route index is absent from the source sheet")
    if any(index < 0 or index >= len(args.route_indices) for index in args.reverse_indices):
        raise ValueError("--reverse-indices refers to an output route, not a source route")
    if args.prefix_points is not None and args.prefix_points < 2:
        raise ValueError("--prefix-points must retain at least two waypoints")
    reverse = set(args.reverse_indices)
    curated = []
    for output_index, source_index in enumerate(args.route_indices):
        selected = routes[source_index]
        if not isinstance(selected, list) or len(selected) < 2:
            raise ValueError(f"source route {source_index} is not a valid polyline")
        if args.prefix_points is not None:
            if args.prefix_points > len(selected):
                raise ValueError(
                    f"--prefix-points {args.prefix_points} exceeds route {source_index} "
                    f"length {len(selected)}"
                )
            selected = selected[: args.prefix_points]
        curated.append(list(reversed(selected)) if output_index in reverse else selected)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                **payload,
                "schema_version": "hm3d-curated-visual-preview-route-sheet-v1",
                "status": "ENGINEERING_PREVIEW_ONLY",
                "agent_count": len(curated),
                "routes_w_m": curated,
                "route_generation": {
                    "method": "fpv-smoke-curated-route-seeds-v1",
                    "source_route_sheet": str(source),
                    "source_route_indices": args.route_indices,
                    "reversed_output_route_indices": sorted(reverse),
                    "retained_prefix_points": args.prefix_points,
                    "criterion": "FPV readability in actual Isaac Sim smoke capture only",
                },
                "formal_route_admission": False,
                "caveat": (
                    "These are curated visual-review routes. They are not evidence of "
                    "collision-free multi-UAV execution, policy behaviour, coverage, target "
                    "discovery, or benchmark results."
                ),
            },
            ensure_ascii=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "agents": len(curated)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
