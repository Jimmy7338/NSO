"""Find measured depth directions supporting newly matched, arm-exclusive surfaces."""

import argparse
import csv
from pathlib import Path
import sys

from evaluate import ROOT, IMPLEMENTATION, helper, digest, load_module, read, require, write_json
import numpy as np
from scipy.spatial import cKDTree


def witnesses(world, samples, trace, first, last):
    remaining = np.arange(len(samples))
    packets = []
    for row in trace[first:last]:
        pose = row["position"]
        world.position, world.heading, world.step_count = tuple(pose), row["heading"], row["step"]
        frame = world.sense()
        require(helper.array_digest(frame.depth_m) == row["depth_values_sha256"],
                f"Depth replay changed at p{row['step']}")
        if not len(remaining):
            continue
        cloud, _ = frame.points(stride=1)
        if len(cloud):
            distance, _ = cKDTree(cloud).query(samples[remaining], distance_upper_bound=.0500000001)
            acquired = np.isfinite(distance)
            if acquired.any():
                packets.append({"paid": row["step"], "pose": [*pose, row["heading"]],
                                "newly_witnessed_reference_samples": int(acquired.sum()),
                                "depth_values_sha256": row["depth_values_sha256"]})
                remaining = remaining[~acquired]
    return packets, len(remaining)


def process(cohort):
    result = ROOT / "results" / cohort
    source = result / "first_divergence.json"
    summary = read(result / "summary.json")
    require(digest(source) == summary["result_sha256"][source.name], "Changed pair surface audit")
    events = [event for event in read(source)["pairs"] if event["contrast"] == "C-B"]
    with (result / "episodes.csv").open() as stream:
        runs = {(row["layout"], row["arm"]): Path(row["run"]) for row in csv.DictReader(stream)}
    freeze = read(ROOT / f"{cohort.upper()}_FREEZE.json")
    scene = load_module(f"independent_depth_witness_{cohort}", Path(freeze["scene_root"]) / "scene.py")
    sys.path.insert(0, str(IMPLEMENTATION))
    rows = []
    for event in events:
        layout = event["layout"]
        first, last = event["same_map_before_paid"], event["matched_final_paid"]
        if last is None:
            continue
        path = result / "surface_membership" / f"{layout}.npz"
        with np.load(path, allow_pickle=False) as arrays:
            require(int(arrays["first"]) == first and int(arrays["clock"]) == last, "Different paired clocks")
            points = arrays["points"]
            before, b, c = (arrays[key] for key in ("before", "control", "treatment"))
        actual_split = event["first_executed_difference_paid"]
        window_begin = actual_split - 1 if actual_split is not None else last
        world = scene.make_world(layout)
        for arm, exclusive in (("B", ~before & b & ~c), ("C", ~before & c & ~b)):
            run = runs[layout, arm]
            manifest = read(run / "manifest.json")
            steps_path = run / "steps.json"
            require(digest(steps_path) == manifest["files_sha256"][steps_path.name], "Changed steps")
            n = int(exclusive.sum())
            packets, unwitnessed = witnesses(world, points[exclusive], read(steps_path), window_begin, last) if n else ([], 0)
            directions = {
                heading: sum(row["newly_witnessed_reference_samples"] for row in packets if row["pose"][2] == heading)
                for heading in range(4)
            }
            rows.append({"layout": layout, "arm": arm, "p_start": first, "p_end": last,
                         "witness_window_after_paid": window_begin,
                         "new_exclusive_samples": n, "direct_depth_witnesses": n-unwitnessed,
                         "unassigned_to_one_raw_packet": unwitnessed, "witnesses_by_heading": directions,
                         "first_matching_depth_packets": packets, "surface_membership_sha256": digest(path)})
        print(cohort, layout, "raw depth direction audit", flush=True)
    write_json(result.parent / f"directional_depth_{cohort}.json",
               {"scope": "Arm-exclusive newly matched whole-scene reference samples at the last common charged clock",
                "method": "Find first actual post-fork range-image projection within 5 cm of each selected reference sample. "
                          "A geometric witness indicates a measured direction and does not assign final TSDF value to one frame.",
                "heading": ["north", "east", "south", "west"], "pairs_audit_sha256": digest(source), "records": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("original","holdout"))
    process(cli.parse_args().cohort)
