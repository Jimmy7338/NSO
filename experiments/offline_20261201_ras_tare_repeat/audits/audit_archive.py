"""Recompute feedback and Matterport A/C checks from original formal logs only."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


ANALYSES = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
ORIGINAL_NSO = "region_independent_floors_20261123"
ORIGINAL_TARE = "tare_four_floor_20261124"
SCAN = "ras_final_scan_20261201"
PRIMARY_PAID = 96
PRIORS = {"radar": 0.5, "camera": 0.5}
TRACE_KEYS = ("step", "action", "position", "heading", "packet_sha256", "packet_chain_sha256")
DISPATCH_KEYS = ("phase_before_action", "selection_call_id", "active_candidate_id",
                 "selected_target_pose", "active_outbound_sha256")


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verification(condition, detail):
    if not condition:
        raise ValueError(detail)


def checked(run, manifest, name):
    path = run / name
    digest = sha(path)
    verification(digest == manifest["files_sha256"][name], f"Manifest mismatch for {path}")
    return path, digest


def load_runs(analyses):
    for study in (ORIGINAL_NSO, SCAN):
        phase_path = analyses / study / "execution/formal/phase_receipt.json"
        filenames = read(phase_path)["episodes"]
        expected_count = 12 if study == ORIGINAL_NSO else 24
        verification(len(filenames) == expected_count, f"Incomplete archived roster in {phase_path}")
        for row in filenames:
            run = Path(row["run_path"])
            result_path = run / "manifest.json"
            verification(sha(result_path) == row["result_sha256"], f"Run receipt mismatch for {run}")
            yield study, row["arm"], run, result_path, phase_path
    tare = analyses / ORIGINAL_TARE
    protocol = tare / "TARE_PROTOCOL.json"
    transport = tare / "results/formal/transport_audit.json"
    audit = read(transport)
    layouts = read(protocol)["layouts"]
    verification(audit["protocol_sha256"] == sha(protocol) and len(layouts) == 4
                 and {(case["layout"], case["status"]) for case in audit["cases"]}
                 == {(layout, "verified_closed_loop") for layout in layouts},
                 "Original TARE verification roster does not match the frozen protocol")
    for layout in layouts:
        run = tare / "execution/formal" / layout
        receipt = read(run / "tare_receipt.json")
        result_path = run / "manifest.json"
        sensor_audit = run.with_suffix(".sensor_audit.json")
        verification(sha(result_path) == receipt["native_manifest_sha256"]
                     and sha(protocol) == receipt["external_protocol_sha256"]
                     and sha(sensor_audit) == receipt["sensor_audit_sha256"],
                     f"Original TARE receipts do not match {run}")
        yield ORIGINAL_TARE, receipt["arm"], run, result_path, run / "tare_receipt.json"


def feedback_audit(analyses):
    for study, arm, run, manifest_path, phase_path in load_runs(analyses):
        manifest = read(manifest_path)
        args_path, args_hash = checked(run, manifest, "attempt.json")
        runtime_path, runtime_hash = checked(run, manifest, "runtime_summary.json")
        global_path, global_hash = checked(run, manifest, "global_choices.json")
        args = read(args_path)["effective_runtime"]["effective_args"]
        modules = read(runtime_path)["modules"]
        ledger, calibration = modules["feedback"], modules["observed_gain_calibration"]
        events = calibration["events"]
        calls = read(global_path)
        expected_feedback = (not args["cpu_disable_feedback"] or args["cpu_force_gain_feedback"]) and not args["cpu_freeze_gain_posterior"]
        verification(args["cpu_planner_revision"] == modules["planner_revision"] == "v10_3_1"
                     and ledger["feedback_enabled"] == (not args["cpu_disable_feedback"])
                     and calibration["feedback_enabled"] == expected_feedback,
                     f"Feedback flag and runtime disagree for {run}")
        verification(len(events) == calibration["observed_actions"] == manifest["paid_actions"]
                     and [event["action_id"] for event in events] == list(range(1, len(events) + 1)),
                     f"Posterior event sequence is incomplete for {run}")
        verification(all(event["feedback_consumed_for_planning"] == expected_feedback for event in events),
                     f"Runtime feedback event flag mismatch for {run}")
        alpha = dict.fromkeys(PRIORS, 1)
        beta = dict(alpha)
        posterior = [PRIORS]
        for event in events:
            for channel in PRIORS:
                observed = event[channel]
                if expected_feedback:
                    alpha[channel] += observed["realized_predicted_cells"]
                    beta[channel] += observed["unrealized_predicted_cells"]
            estimated = {k: alpha[k] / (alpha[k] + beta[k]) for k in PRIORS}
            verification(all(math.isclose(event["posterior_after"][k], estimated[k], abs_tol=1e-13)
                             for k in estimated), f"Recomputed Beta posterior differs for {run}")
            posterior.append(estimated)
        verification(calibration["alpha"] == alpha and calibration["beta"] == beta
                     and all(math.isclose(calibration["posterior_mean"][k], posterior[-1][k], abs_tol=1e-13)
                             for k in PRIORS), f"Final adaptive posterior differs for {run}")
        resolution = manifest["initial_grid_resolution_m"]
        checked_rows = 0
        for call in calls:
            for candidate in call["outputs"].get("score_audit", []):
                calibrated = candidate["gain_posterior"]
                elapsed = call["action_id"]
                verification(all(math.isclose(calibrated[k], posterior[elapsed][k], abs_tol=1e-13)
                                 for k in PRIORS), f"Global candidate used a stale posterior in {run}")
                expected = resolution ** 2 * (candidate["predicted_radar_cells"] * calibrated["radar"]
                                              + candidate["predicted_camera_cells"] * calibrated["camera"])
                verification(math.isclose(expected, candidate["coverage_only_proxy"], abs_tol=1e-10),
                             f"Candidate coverage score differs from its posterior-weighted cells in {run}")
                checked_rows += 1
        if arm in ("TARE_sensor_transfer", "F_strict"):
            verification(not calls and modules["plans"] == 0, f"External baseline unexpectedly used NSO in {run}")
        yield {
            "study": study, "layout": manifest["layout"], "arm": arm,
            "paid_actions": manifest["paid_actions"], "use_igcr": args["use_igcr"],
            "cpu_disable_feedback": args["cpu_disable_feedback"], "cpu_force_gain_feedback": args["cpu_force_gain_feedback"],
            "cpu_freeze_gain_posterior": args["cpu_freeze_gain_posterior"],
            "ledger_feedback_active": ledger["feedback_enabled"], "gain_calibration_active": calibration["feedback_enabled"],
            "consume_predicted_attempts": calibration["consume_predicted_attempts"],
            "observed_gain_events": len(events),
            "posterior_transition_events": sum(a != b for a, b in zip(posterior, posterior[1:])),
            "radar_alpha": alpha["radar"], "radar_beta": beta["radar"],
            "camera_alpha": alpha["camera"], "camera_beta": beta["camera"],
            "radar_posterior_final": calibration["posterior_mean"]["radar"],
            "camera_posterior_final": calibration["posterior_mean"]["camera"],
            "native_global_calls": len(calls), "posterior_weighted_score_rows_verified": checked_rows,
            "external_planner_bypassed_nso_rank": arm in ("TARE_sensor_transfer", "F_strict"),
            "run_path": str(run), "phase_or_transport_receipt_path": str(phase_path),
            "phase_or_transport_receipt_sha256": sha(phase_path), "manifest_sha256": sha(manifest_path),
            "attempt_sha256": args_hash, "runtime_summary_sha256": runtime_hash, "global_choices_sha256": global_hash,
        }


def trace_delta(steps, other, keys):
    return next((x["step"] for x, y in zip(steps, other) if any(x[k] != y[k] for k in keys)), None)


def candidates_at_start(analyses, phase, start_index):
    layout = f"ras01_mp3d_habitat_example_compact_s{start_index}"
    result, paths = {}, {}
    for arm in ("A", "B", "C"):
        job, = (row for row in phase["episodes"] if row["layout"] == layout and row["arm"] == arm)
        run = Path(job["run_path"])
        native = read(run / "manifest.json")
        verification(sha(run / "manifest.json") == job["result_sha256"], str(run))
        names = ("steps.json", "global_choices.json", "scoring_triplet.jsonl", "paid_96/checkpoint.json")
        checked_logs = {name: checked(run, native, name) for name in names}
        steps, global_choices, scores, p96 = (reader(checked_logs[name][0]) for reader, name
                                             in zip((read, read, read_lines, read), names, strict=True))
        verification(steps[PRIMARY_PAID - 1]["step"] == p96["actual_paid"] == PRIMARY_PAID,
                     f"Missing exact p96 for {run}")
        result[arm] = steps, global_choices, scores
        paths[arm] = {name: {"path": str(path), "sha256": digest} for name, (path, digest) in checked_logs.items()}
    return layout, result, paths


def source_decision(row, results, arm):
    steps, calls, _ = results[arm]
    paid, call = row["paid_before"], row["selection_call_id"]
    native, = (event for event in calls if event["call_id"] == call)
    active_id = row["actual_candidate_id"]
    selected = native["outputs"]["selected"]
    verification(row["active_arm"] == arm and not row["archived_decision_shadow"] and native["action_id"] == paid
                 and (selected["candidate_id"] if selected is not None else None) == active_id
                 and row["chosen_candidate_id_by_arm"][arm] == active_id, f"Selection receipt mismatch at {arm}/{paid}")
    return selected, [s["step"] for s in steps if active_id is not None
                       and s["selection_call_id"] == call and s["active_candidate_id"] == active_id]


def candidate_audit(analyses):
    phase_path = analyses / SCAN / "execution/formal/phase_receipt.json"
    phase = read(phase_path)
    decisions, candidates, evidence = [], [], []
    for start in (1, 2):
        layout, results, paths = candidates_at_start(analyses, phase, start)
        logged = {arm: {row["paid_before"]: row for row in result[2]} for arm, result in results.items()}
        actions_a, actions_c = (results[arm][0] for arm in "AC")
        first_diff = trace_delta(actions_a, actions_c, TRACE_KEYS)
        prefix = first_diff - 1 if first_diff else min(len(actions_a), len(actions_c))
        verification(prefix >= PRIMARY_PAID, f"Contradiction in p96 claim for {layout}")
        verification(trace_delta(actions_a[:PRIMARY_PAID], results["B"][0][:PRIMARY_PAID], TRACE_KEYS) is None,
                     f"Contradiction in A/B p96 trace for {layout}")
        verification(trace_delta(actions_a[:PRIMARY_PAID], actions_c[:PRIMARY_PAID], DISPATCH_KEYS) is None,
                     f"A/C dispatch paths differ by p96 in {layout}")
        prefix_calls = {arm: {paid for paid in logged[arm] if paid <= prefix} for arm in "AC"}
        verification(prefix_calls["A"] == prefix_calls["C"], f"Incomplete same-state calls for {layout}")
        primary_calls = {paid for paid in prefix_calls["A"] if paid < PRIMARY_PAID}
        verification(primary_calls == {paid for paid in logged["B"] if paid < PRIMARY_PAID},
                     f"Incomplete three-arm primary calls for {layout}")
        tsdf_control = {"calls": len(primary_calls), "rank_changed_at_paid_before": [], "target_changes": []}
        for paid in sorted(prefix_calls["A"]):
            a, c = logged["A"][paid], logged["C"][paid]
            checked_fields = ("start_pose", "remaining_paid", "packet_sha256", "observed_belief_sha256",
                              "candidate_rows", "ranking_candidate_ids_by_arm", "chosen_candidate_id_by_arm",
                              "decision_origin", "selection_call_id")
            verification(all(a[field] == c[field] for field in checked_fields),
                         f"Candidate comparison states not aligned in {layout} at {paid}")
            ranks = a["ranking_candidate_ids_by_arm"]
            rank_a, rank_c = ({k: n for n, k in enumerate(ranks[arm], 1)} for arm in "AC")
            verification(rank_a.keys() == rank_c.keys(), f"A/C used different eligible pools {layout}/{paid}")
            selected_a, dispatched_a = source_decision(a, results, "A")
            selected_c, dispatched_c = source_decision(c, results, "C")
            if paid in primary_calls:
                b = logged["B"][paid]
                verification(all(a[field] == b[field] for field in checked_fields),
                             f"TSDF baseline comparison states not aligned in {layout} at {paid}")
                selected_b, dispatched_b = source_decision(b, results, "B")
                if ranks["A"] != ranks["B"]:
                    tsdf_control["rank_changed_at_paid_before"].append(paid)
                if a["actual_candidate_id"] != b["actual_candidate_id"]:
                    tsdf_control["target_changes"].append({
                        "paid_before": paid, "candidate_A": a["actual_candidate_id"],
                        "candidate_B": b["actual_candidate_id"], "target_A": selected_a["pose"],
                        "target_B": selected_b["pose"], "first_primitive_paid_A": min(dispatched_a),
                        "first_primitive_paid_B": min(dispatched_b),
                    })
            for candidate in a["candidate_rows"]:
                candidate_id = candidate["candidate_id"]
                gain = candidate["gain_m2_by_arm"]
                verification(math.isclose(gain["C"] - gain["A"], candidate["surface_reobservation_proxy_m2"],
                                          abs_tol=1e-10), f"Unexpected candidate score deltas in {layout}/{paid}")
                candidates.append({
                    "layout": layout, "start": start, "paid_before": paid, "call": a["selection_call_id"],
                    "candidate_id": candidate_id, "pose": json.dumps(candidate["pose"]),
                    "eligible_in_active_ranking": candidate_id in rank_a, "rank_A": rank_a.get(candidate_id),
                    "rank_C": rank_c.get(candidate_id), "score_A_proxy_m2": gain["A"], "score_C_proxy_m2": gain["C"],
                    "surface_addition_proxy_m2": candidate["surface_reobservation_proxy_m2"],
                    "top_A": candidate_id == a["actual_candidate_id"], "top_C": candidate_id == c["actual_candidate_id"],
                })
            scored = [entry for entry in a["candidate_rows"] if entry["candidate_id"] in rank_a]
            deltas = [entry["surface_reobservation_proxy_m2"] for entry in scored]
            decisions.append({
                "layout": layout, "start": start, "paid_before": paid, "call": a["selection_call_id"],
                "in_primary_prefix": paid < PRIMARY_PAID, "selection_origin": a["decision_origin"],
                "matching_state_packet_sha256": a["packet_sha256"],
                "matching_observed_belief_sha256": a["observed_belief_sha256"],
                "candidates_logged": len(a["candidate_rows"]), "eligible_ranked_candidates": len(scored),
                "eligible_scores_increased": sum(value > 1e-12 for value in deltas),
                "max_eligible_score_increase_proxy_m2": max(deltas, default=0),
                "ranking_changed": ranks["A"] != ranks["C"],
                "rank_A": json.dumps(ranks["A"]), "rank_C": json.dumps(ranks["C"]),
                "top_A": a["actual_candidate_id"], "top_C": c["actual_candidate_id"],
                "top_changed": a["actual_candidate_id"] != c["actual_candidate_id"],
                "target_A": json.dumps(selected_a["pose"]) if selected_a else None,
                "target_C": json.dumps(selected_c["pose"]) if selected_c else None,
                "first_primitive_paid_A": min(dispatched_a, default=None),
                "first_primitive_paid_C": min(dispatched_c, default=None),
            })
        end = {}
        for arm in "AC":
            if 190 in logged[arm]:
                row = logged[arm][190]
                end[arm] = {**{key: row[key] for key in ("paid_before", "packet_sha256", "observed_belief_sha256",
                            "chosen_candidate_id_by_arm", "actual_candidate_id")},
                            "candidate_gains": [cand["gain_m2_by_arm"] for cand in row["candidate_rows"]],
                            "trajectory_prefix_sha256": results[arm][0][189]["packet_chain_sha256"]}
        evidence.append({"layout": layout, "start": start, "paths": paths,
                         "terminal_paid": {arm: len(results[arm][0]) for arm in ("A", "B", "C")},
                         "first_trace_difference_A_vs_C": first_diff,
                         "first_trace_difference_A_vs_B": trace_delta(actions_a, results["B"][0], TRACE_KEYS),
                         "first_A_C_position_difference": trace_delta(actions_a, actions_c, ("position",)),
                         "A_C_trace_identical_through_paid": prefix, "tsdf_B_vs_A_primary_control": tsdf_control,
                         "late_native_gate_observations_after_divergence": end})
    return decisions, candidates, evidence


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def source_hashes(analyses):
    actor_names = ("cpu_four_modules_v10.py", "observed_gain_calibration_v10_1.py", "exploration_joint_policy.py")
    results = {}
    paths = [analyses / study / "FORMAL_FREEZE.json" for study in (ORIGINAL_NSO, SCAN)]
    for path in paths:
        frozen = read(path)
        actor_sources = {name: digest for name, digest in frozen["actor_files"].items()
                         if Path(name).name in actor_names}
        verification(len(actor_sources) == len(actor_names), f"Missing actor hash in {path}")
        verification(all(sha(Path(name)) == digest for name, digest in actor_sources.items()),
                     f"Frozen source changed under {path.parent.name}")
        results[str(path)] = {"freeze": sha(path), "gain_source_sha256": actor_sources}
    path = analyses / ORIGINAL_TARE / "TARE_PROTOCOL.json"
    tare = read(path)
    app_files = {str((path.parent / name).resolve()): digest for name, digest in tare["files_sha256"].items()
                 if Path(name).name in ("run_tare.py", "tare_worker.py")}
    verification(len(app_files) == 2 and all(sha(Path(name)) == digest for name, digest in app_files.items()),
                 "Frozen TARE bridge source changed")
    results[str(path)] = {"protocol": sha(path), "bridge_source_sha256": app_files}
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--analyses-root", type=Path, default=ANALYSES)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    destination = args.output
    sources = source_hashes(args.analyses_root)
    feedback = list(feedback_audit(args.analyses_root))
    decisions, candidates, per_start = candidate_audit(args.analyses_root)
    write_csv(destination / "sensor_feedback.csv", feedback)
    write_csv(destination / "scanned_candidate_decisions.csv", decisions)
    write_csv(destination / "scanned_candidate_scores.csv", candidates)
    cohorts = {study: Counter(row["arm"] for row in feedback if row["study"] == study)
               for study in (ORIGINAL_NSO, ORIGINAL_TARE, SCAN)}
    payload = {"status": "pass", "offline_replay_executed": False, "audited_evidence_origin": "original formal run logs",
               "p96_primary_paid": PRIMARY_PAID, "feedback_cohorts": cohorts,
               "source_hash_provenance": sources, "per_start_trace_and_source_evidence": per_start}
    (destination / "ARCHIVAL_AUDIT_PROVENANCE.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
