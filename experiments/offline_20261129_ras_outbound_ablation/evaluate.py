"""Score the two frozen A/B/C matrices and substantiate the first route splits."""

import argparse
from collections import defaultdict
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "external_autonomous_reacquisition_20261126"
helper_spec = importlib.util.spec_from_file_location("frozen_20261126_measurement", ARCHIVE / "evaluate.py")
helper = importlib.util.module_from_spec(helper_spec)
helper_spec.loader.exec_module(helper)
digest, read, require = helper.digest, helper.read, helper.require
load_module, measurement_engine = helper.load_module, helper.measurement_engine
frozen_reference, snapshot_row = helper.frozen_reference, helper.snapshot_row
restore_observation_clock = helper.restore_observation_clock
write_csv, write_json = helper.write_csv, helper.write_json
IMPLEMENTATION = helper.IMPLEMENTATION

ARMS = ("A", "B", "C")
CONTRASTS = (("C-B", "C", "B"), ("B-A", "B", "A"), ("C-A", "C", "A"))
FIXED = (96, 192)
METRICS = ("C_free", "F1_scene_05cm", "J")
RAW = ("action", "position", "heading", "collision", "depth_values_sha256", "rgb_values_sha256", "scan_ranges_sha256")
DECISION = "outbound_triplet.jsonl"


def validate_schedule(cohort):
    freeze_path = ROOT / f"{cohort.upper()}_FREEZE.json"
    receipt_path = ROOT / "execution" / cohort / "phase_receipt.json"
    freeze, phase = read(freeze_path), read(receipt_path)
    jobs = {(job["layout"], job["arm"]): job for job in freeze["jobs"]}
    receipts = {(job["layout"], job["arm"]): job for job in phase["episodes"]}
    layouts = list(dict.fromkeys(key[0] for key in jobs))
    require(freeze["budget"] == 192 and freeze["capture_paid"] == [0, 48, 96, 144, 192]
            and phase["freeze_sha256"] == digest(freeze_path)
            and len(jobs) == len(freeze["jobs"]) == len(receipts) == len(phase["episodes"]) == 12
            and set(jobs) == set(receipts) == {(layout, arm) for layout in layouts for arm in ARMS},
            f"Invalid frozen twelve-run matrix in {cohort}")
    require(len(layouts) == 4, f"Unexpected number of locked starts in {cohort}")
    for title in ("actor_initial_files", "actor_files", "simulator_only_files", "evaluator_files", "qualification_files"):
        for path, expected in freeze.get(title, {}).items():
            require(digest(path) == expected, f"Modified {title} asset: {path}")
    require(not any("evaluator_references" in Path(path).parts for path in freeze["actor_files"]),
            f"The {cohort} actor has access to evaluation references")
    return freeze, phase, layouts, receipts, {"freeze_sha256": digest(freeze_path), "receipt_sha256": digest(receipt_path)}


def read_native(cohort, layout, arm, reference, receipt, provenance, freeze, weighted):
    run = Path(receipt["run_path"]).resolve()
    want = ROOT / "execution" / cohort / layout / arm
    require(run.name == "run" and run.parent.name.startswith("attempt_") and run.parent.parent == want,
            f"Unexpected attempt path: {run}")
    require(receipt["freeze_sha256"] == provenance["freeze_sha256"], f"Run freeze changed: {run}")
    if receipt["result_path"]:
        require(digest(receipt["result_path"]) == receipt["result_sha256"], f"Wrong worker result hash: {run}")
    if receipt["exit_code"]:
        return {"status": "technical_failure", "run": run, "stop_reason": "technical_failure",
                "exit_code": receipt["exit_code"], "seconds": None}
    m, manifest_digest = weighted.engine.verify_manifest(run, "manifest.json")
    initial = reference["initial"]
    require(m["cold_started_at_paid_zero"] and m["actual_closed_loop"] and not m["evaluator_inputs_read_by_actor"]
            and m["layout"] == layout and m["arm"] == arm
            and m["initial_packet_sha256"] == initial["initial_packet_sha256"]
            and m["initial_owner_sha256"] == initial["initial_owner_sha256"]
            and m["runner_freeze_sha256"] == provenance["freeze_sha256"]
            and m["source_protocol_sha256"] == freeze["protocol_sha256"]
            and m["native_budget"] == 192 and (m["global_mode"], m["local_mode"]) == ("G", "S")
            and manifest_digest == receipt["result_sha256"], f"Changed native execution configuration: {run}")
    require(digest(run / DECISION) == m["files_sha256"][DECISION], f"Unbound score audit: {run}")
    decisions = []
    for line in (run / DECISION).read_text().splitlines():
        if line.strip():
            decisions.append(json.loads(line))
    trace = read(run / "steps.json")
    weighted.native.verify_trace(trace, initial, freeze["budget"], m)
    weighted.native.verify_action_guard(trace, freeze["budget"])
    with np.load(run / "observed_belief_trace.npz", allow_pickle=False) as data:
        clocks, beliefs = data["paid"], data["belief"]
    mask = reference["reachable"]
    require(np.array_equal(clocks, np.arange(len(trace) + 1)) and beliefs.shape == (len(clocks), *mask.shape)
            and np.isin(beliefs, (-1, 0, 1)).all(), f"Belief clock mismatch: {run}")
    counts = np.sum((beliefs == 0) & mask, axis=(1, 2))
    threshold = (95 * int(mask.sum()) + 99) // 100
    passed = np.flatnonzero(counts >= threshold)
    termination = read(run / "runtime_summary.json")["termination"]
    end = [*trace[-1]["position"], trace[-1]["heading"]] if trace else initial["anchor"]
    raw = read(run / "initial_raw_rgbd_scan_sha256.json")
    require(termination["final_action_id"] == m["paid_actions"] == len(trace) and end == m["final_pose"]
            and m["returned"] == (end == initial["anchor"]) and raw["step"] == 0
            and raw["packet_sha256"] == initial["initial_packet_sha256"], f"Terminal or cold receipt mismatch: {run}")
    require(all(0 <= decision["paid_before"] <= len(trace) for decision in decisions),
            f"Scoring audit outside paid clocks: {run}")
    guards = read(run / "regional_guards.json")
    visits_anchor = [row["step"] for row in trace
                     if [*row["position"], row["heading"]] == initial["anchor"]]
    return {"status": "completed_execution", "run": run, "manifest": m, "manifest_sha256": manifest_digest,
            "trace": trace, "beliefs": beliefs, "counts": counts, "initial_raw": raw, "decisions": decisions,
            "actual_paid": len(trace), "A95_paid": int(passed[0]) if len(passed) else None,
            "stop_reason": termination["reason"], "end_pose": end, "returned_to_anchor": end == initial["anchor"],
            "end_at_anchor_cell": end[:2] == initial["anchor"][:2], "collisions": m["collisions"],
            "last_anchor_paid": visits_anchor[-1] if visits_anchor else None,
            "path_length_m": trace[-1]["path_length_m"] if trace else 0.,
            "regional_guard_events": len(guards),
            "decision_wall_s_total": sum(row.get("decision_wall_s", 0.) or 0. for row in trace),
            "native_return_actions": sum(x["phase_before_action"] == "return" for x in trace)}


def first_motion_difference(left, right):
    if "trace" not in left or "trace" not in right:
        return None
    require(left["initial_raw"] == right["initial_raw"], "Paired runs differ at cold start")
    for lhs, rhs in zip(left["trace"], right["trace"]):
        if any(lhs[k] != rhs[k] for k in RAW):
            return lhs["step"]
    return None


def choose_set(decision):
    return decision.get("chosen_candidate_id_by_arm", {})


def describe_decision(run, decision):
    copy = dict(decision)
    if relative := copy.get("surface_prediction_file"):
        prediction = run["run"] / relative
        require(prediction.resolve().is_relative_to(run["run"].resolve()), "Untrusted surface forecast path")
        require(digest(prediction) == run["manifest"]["files_sha256"][relative],
                "Unbound predicted surface record")
        copy["surface_prediction_sha256"] = digest(prediction)
    return copy


def executed_decision(run, decision):
    call = decision["selection_call_id"]
    local = [row for row in read(run["run"] / "local_choices.json") if row["selection_call_id"] == call]
    identifier = decision["actual_candidate_id"]
    motion = [row for row in run["trace"] if row["selection_call_id"] == call
              and row["active_candidate_id"] == identifier]
    return {
        "actual_candidate_id": identifier, "selection_call_id": call,
        "local_route": [{key: row.get(key) for key in ("selected_outbound_states", "selected_outbound_actions",
                                                        "selection_call_id", "active_local_route_id")} for row in local],
        "authorized_actual_motion": [{key: row[key] for key in ("step", "position", "heading", "action", "collision",
                                             "depth_values_sha256", "phase_before_action")} for row in motion],
    }


def same_state_route_evidence(left_id, right_id, left, right, first_motion):
    if "decisions" not in left or "decisions" not in right:
        return None, {}
    end = min(left["actual_paid"], right["actual_paid"])
    # A dispatch at paid p commits the first action at p+1.
    latest_shared = end if first_motion is None else first_motion - 1
    categorize = lambda row: (row["paid_before"], row["selection_call_id"])
    right_rows = {categorize(row): row for row in right["decisions"]}
    shared, different, positive, witnessed = 0, 0, 0, None
    for decision in left["decisions"]:
        paid = decision["paid_before"]
        if paid > latest_shared or categorize(decision) not in right_rows:
            continue
        peer = right_rows[categorize(decision)]
        if any(decision.get(key) != peer.get(key) for key in ("packet_sha256", "observed_belief_sha256")):
            continue
        if decision["candidate_rows"] != peer["candidate_rows"] or choose_set(decision) != choose_set(peer):
            continue
        if left_id not in choose_set(decision) or right_id not in choose_set(decision):
            continue
        shared += 1
        positive += any(row["surface_reobservation_proxy_m2"] > 1e-12
                        for row in decision["candidate_rows"])
        picks = choose_set(decision)
        if picks[left_id] != picks[right_id]:
            different += 1
            if witnessed is None:
                witnessed = describe_decision(left, decision) | {
                    "executions": {left_id: executed_decision(left, decision), right_id: executed_decision(right, peer)},
                    "paired_surface_prediction": describe_decision(right, peer).get("surface_prediction_sha256"),
                }
    return witnessed, {"common_scored_calls": shared, "nonzero_surface_calls": positive,
                      "different_first_candidate_calls": different}


def snapshot_masks(data, tick, named, ref, weighted, metric):
    row, _ = named[tick]
    entry = "terminal" if data["actual_paid"] == tick else f"paid_{tick}" if tick else "start"
    mesh = weighted.files.read_mesh(data["run"] / entry / "native_mesh.ply")
    from open3d.core import Tensor
    samples = ref["samples"]["scene"]
    matched = (metric.ray_scene(mesh).compute_distance(Tensor(samples), nthreads=1).numpy() <= .05
               if len(mesh.triangles) else np.zeros(len(samples), dtype=bool))
    require(abs(float(matched.mean()) - row["r_scene_05cm"]) < 1e-12,
            "Native saved surface membership disagrees with evaluator recall")
    return row, {"scene": matched, "correct_free": ref["reachable"] & (data["beliefs"][tick] == 0)}


def measure_run(run, needed_masks, ref, scene, layout, weighted, metric):
    if "trace" not in run:
        return {}, {}
    final = run["actual_paid"]
    captures = [(str(k), f"paid_{k}") for k in FIXED] + [("terminal", "terminal")]
    named, by_clock = {}, {}
    for key, label in captures:
        result = snapshot_row(run, label, ref, weighted, metric)
        require((result is not None) == (key == "terminal" or int(key) <= final),
                f"Unexpected fixed-clock outcome at {run['run']}, {key}")
        named[key] = result[0] if result else None
        if result:
            by_clock[result[0]["actual_paid"]] = result
    masks = {tick: snapshot_masks(run, tick, by_clock, ref, weighted, metric)
             for tick in needed_masks & by_clock.keys()}
    if wanted := needed_masks - by_clock.keys():
        masks |= restore_observation_clock(run, wanted, ref, scene, layout, weighted, metric)
    return named, masks


def observation_rows(run, first, last):
    return [{"step": row["step"], "position": row["position"], "heading": row["heading"],
             "depth_values_sha256": row["depth_values_sha256"], "action": row["action"]}
            for row in run["trace"][first - 1:last]]


def paired_row(cohort, floor, layout, contrast, left, right, checkpoint, a, b):
    row = {"cohort": cohort, "floor": floor, "layout": layout, "contrast": contrast, "checkpoint": checkpoint,
           "left_arm": left, "right_arm": right, "paired_available": a is not None and b is not None}
    for arm, data in (("left", a), ("right", b)):
        row[f"{arm}_paid"] = data["actual_paid"] if data else None
        for metric in METRICS:
            row[f"{arm}_{metric}"] = data[metric] if data else None
    for metric in METRICS:
        row[f"delta_{metric}_pp"] = 100 * (a[metric] - b[metric]) if row["paired_available"] else None
    if row["paired_available"] and checkpoint != "terminal":
        require(row["left_paid"] == row["right_paid"], f"Unequal clocks in a fixed-time row: {row}")
    return row


def aggregates(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cohort"], row["contrast"], row["checkpoint"])].append(row)
    table = []
    for (cohort, contrast, clock), population in groups.items():
        valid = [row for row in population if row["paired_available"]]
        for metric in METRICS:
            grouped = defaultdict(list)
            key = f"delta_{metric}_pp"
            for row in valid:
                grouped[row["floor"]].append(row[key])
            per_floor = {floor: statistics.fmean(values) for floor, values in sorted(grouped.items())}
            for floor, avg in per_floor.items():
                table.append(dict(cohort=cohort, contrast=contrast, checkpoint=clock, metric=metric,
                                  unit="floor", floor=floor, available_pairs=len(grouped[floor]), delta_mean_pp=avg))
            values = list(per_floor.values())
            table.append(dict(cohort=cohort, contrast=contrast, checkpoint=clock, metric=metric, unit="equal_floor",
                              floor=None, available_pairs=len(valid), registered_pairs=len(population),
                              available_floors=len(values), delta_mean_pp=statistics.fmean(values) if values else None,
                              wins=sum(v > 1e-9 for v in values), ties=sum(abs(v) <= 1e-9 for v in values),
                              losses=sum(v < -1e-9 for v in values),
                              start_wins=sum(row[key] > 1e-9 for row in valid),
                              start_ties=sum(abs(row[key]) <= 1e-9 for row in valid),
                              start_losses=sum(row[key] < -1e-9 for row in valid)))
    return table


def evidence_summary(run, first, paid, start_matches, finish_matches, area_weight):
    new = ~start_matches & finish_matches
    lost = start_matches & ~finish_matches
    return {"new_reference_samples": int(new.sum()), "lost_reference_samples": int(lost.sum()),
            "new_reference_area_m2": float(new.sum() * area_weight),
            "lost_reference_area_m2": float(lost.sum() * area_weight),
            "directional_depth_observations": observation_rows(run, first + 1, paid)}


def evaluate(cohort, output):
    freeze, phase, layouts, receipts, provenance = validate_schedule(cohort)
    scene_root = Path(freeze["scene_root"])
    scene = load_module(f"ras_{cohort}_frozen_world", scene_root / "scene.py")
    sys.path.insert(0, str(IMPLEMENTATION))
    weighted, metric = measurement_engine()
    metadata = read(scene_root / "actor_freeze_holdout.json")["layouts"]
    sources = {row["layout"]: row.get("source_floor", row["layout"]) for row in metadata if isinstance(row, dict)}
    output.mkdir(parents=True, exist_ok=False)
    episodes, checkpoint_rows, pair_rows, evidence, coverage_rows = [], [], [], [], []
    snapshots = output / "surface_membership"
    snapshots.mkdir()
    for layout in layouts:
        ref = frozen_reference(scene_root, layout, freeze, weighted)
        floor = sources.get(layout, layout)
        scope = {"cohort": cohort, "floor": floor, "layout": layout}
        runs = {arm: read_native(cohort, layout, arm, ref, receipts[layout, arm], provenance, freeze, weighted)
                for arm in ARMS}
        needed = {arm: set() for arm in ARMS}
        plans = {}
        for tag, left, right in CONTRASTS:
            l, r = runs[left], runs[right]
            divergence = first_motion_difference(l, r)
            last = min(l["actual_paid"], r["actual_paid"]) if "trace" in l and "trace" in r else None
            witness, counts = same_state_route_evidence(left, right, l, r, divergence)
            if last is not None:
                # For identical trajectories, the two native surface masks at the last clock
                # still provide a meaningful check and a possible tied case.
                first = witness["paid_before"] if witness else divergence - 1 if divergence else last
                for arm in (left, right):
                    needed[arm].update((first, last))
            else:
                first = None
            plans[tag] = dict(last=last, first=first, motion=divergence, witness=witness, counts=counts)
        named, masks = {}, {}
        for arm, run in runs.items():
            named[arm], masks[arm] = measure_run(run, needed[arm], ref, scene, layout, weighted, metric)
            common = scope | {"arm": arm}
            row = common | {name: run.get(name) for name in (
                "status", "actual_paid", "A95_paid", "stop_reason", "end_pose", "returned_to_anchor",
                "end_at_anchor_cell", "collisions", "native_return_actions", "last_anchor_paid", "path_length_m",
                "regional_guard_events", "decision_wall_s_total", "manifest_sha256")}
            row |= {"reachable_cells": int(ref["reachable"].sum()), "reach_mask_sha256": ref["mask_file_sha256"],
                    "surface_samples_sha256": ref["reference_samples_sha256"], "run": str(run["run"])}
            episodes.append(row | {f"terminal_{name}": named[arm].get("terminal", {}).get(name) for name in METRICS})
            for ck, measured in named[arm].items():
                checkpoint_rows.append(common | {"checkpoint": ck, "available": measured is not None} | (measured or {}))
            if "counts" in run:
                coverage_rows.extend(common | {"paid": paid, "correct_free_cells": int(count),
                    "reachable_cells": row["reachable_cells"], "C_free": int(count) / row["reachable_cells"]}
                    for paid, count in enumerate(run["counts"]))
        for tag, left, right in CONTRASTS:
            for ck in (*map(str, FIXED), "terminal"):
                row = paired_row(cohort, floor, layout, tag, left, right, ck, named[left].get(ck), named[right].get(ck))
                pair_rows.append(row)
            plan = plans[tag]
            last, first = plan["last"], plan["first"]
            lm, rm = (masks[arm].get(last) for arm in (left, right))
            row = paired_row(cohort, floor, layout, tag, left, right, "last_common", lm[0] if lm else None, rm[0] if rm else None)
            for side, arm in (("left", left), ("right", right)):
                row[f"{side}_A95_paid"] = runs[arm].get("A95_paid")
            pair_rows.append(row)
            event = scope | {"contrast": tag, "first_executed_difference_paid": plan["motion"], "same_map_before_paid": first,
                             "matched_final_paid": last, "first_scored_route_difference": plan["witness"]} | plan["counts"]
            if last is not None:
                start_left, start_right = (masks[arm][first][1] for arm in (left, right))
                require(np.array_equal(start_left["scene"], start_right["scene"])
                        and np.array_equal(runs[left]["beliefs"][first], runs[right]["beliefs"][first]),
                        f"A/B/C states are already different at common fork {layout} {tag} {first}")
                area = ref["weights"]["scene"]
                event["left"] = evidence_summary(runs[left], first, last, start_left["scene"], lm[1]["scene"], area)
                event["right"] = evidence_summary(runs[right], first, last, start_right["scene"], rm[1]["scene"], area)
                diff = {"left_only": int((lm[1]["scene"] & ~rm[1]["scene"]).sum()),
                        "right_only": int((rm[1]["scene"] & ~lm[1]["scene"]).sum())}
                event["matched_surface_difference"] = diff | {f"{k}_area_m2": v * area for k, v in diff.items()}
                if tag == "C-B":
                    np.savez_compressed(snapshots / f"{layout}.npz", points=ref["samples"]["scene"], before=start_left["scene"],
                                        control=rm[1]["scene"], treatment=lm[1]["scene"], resolution=ref["initial"]["actual_config"]["resolution_m"],
                                        belief=runs[right]["beliefs"][first], anchor=np.asarray(ref["initial"]["anchor"]),
                                        first=first, clock=last)
            evidence.append(event)
        print(f"{cohort} {layout} " + " ".join(f"{arm}={run.get('actual_paid', 'failed')}" for arm, run in runs.items()), flush=True)
    for name, rows in (("episodes", episodes), ("checkpoints", checkpoint_rows), ("paired_metrics", pair_rows),
                       ("paired_floor_means", aggregates(pair_rows)), ("coverage_curve", coverage_rows)):
        write_csv(output / f"{name}.csv", rows, ("cohort", "floor", "layout"))
    write_json(output / "first_divergence.json", {"scope": cohort, "provenance": provenance,
                "direction_code": {"0": "north", "1": "east", "2": "south", "3": "west"}, "pairs": evidence})
    write_json(output / "summary.json", {"cohort": cohort, "layout_count": len(layouts),
               "floors": sorted({e["floor"] for e in episodes}), "completed": sum(e["status"] == "completed_execution" for e in episodes),
               "provenance": provenance, "primary_contrast": "C-B", "equal_floor_estimates":
               [row for row in aggregates(pair_rows) if row["unit"] == "equal_floor"],
               "result_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("original", "holdout"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    evaluate(args.cohort, (args.out or ROOT / "results" / args.cohort).resolve())
