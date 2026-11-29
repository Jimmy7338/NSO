"""Verify scoped scoring, native dispatch, and matched surface-forecast archives."""

from argparse import ArgumentParser
from itertools import combinations
from math import isclose
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("A", "B", "C")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def actual_pose(step):
    return [*step["position"], step["heading"]]


def scores_agree(expected, actual):
    return isclose(expected, actual, abs_tol=1e-10, rel_tol=1e-12)


def inspect_predictions(run, captures, manifest, decision, beliefs):
    path = decision["surface_prediction_file"]
    if path is None:
        assert not decision["first_disagreement_contrasts"]
        return
    call = decision["selection_call_id"]
    state = f"shared_state_call_{call:04d}.npz"
    expected = decision["candidate_rows"]
    for file in (path, state):
        assert sha(run/file) == manifest["files_sha256"][file]
    with np.load(run / path, allow_pickle=False) as data:
        point_count = len(data["points_xyz_m"])
        ids = data["candidate_ids"]
        indptr = data["candidate_indptr"]
        weight = data["contribution_m2"]
        positive = data["point_index"]
        best_pose = data["poses_rc_heading"][data["strongest_view_pose_index"]]
        assert ids.tolist() == [record["candidate_id"] for record in expected]
        assert len(indptr) == len(ids)+1 and indptr[0] == 0 and indptr[-1] == len(weight)
        assert np.all((positive >= 0) & (positive < point_count))
        assert np.all(weight > 0)
        for row, lo, hi in zip(expected, indptr[:-1], indptr[1:], strict=True):
            assert len(set(positive[lo:hi])) == hi-lo
            assert set(map(tuple, best_pose[lo:hi])) <= set(map(tuple, row["outbound_states"][1:]))
            assert scores_agree(float(weight[lo:hi].sum()), row["surface_reobservation_proxy_m2"])
    with np.load(run / state, allow_pickle=False) as data:
        assert np.array_equal(data["belief"], beliefs[decision["paid_before"]])
    captures.append({"selection_call_id":call, "prediction_sha256":manifest["files_sha256"][path],
                     "shared_state_sha256":manifest["files_sha256"][state]})


def validate_run(entry):
    run = Path(entry["run_path"])
    if entry["exit_code"]:
        return {"status":"technical_failure"}
    manifest = read(run/"manifest.json")
    assert sha(run/"manifest.json") == entry["result_sha256"]
    for filename in ("outbound_triplet.jsonl", "steps.json", "global_choices.json", "local_choices.json",
                     "regional_choices.json", "audit.json", "observed_belief_trace.npz"):
        assert sha(run/filename) == manifest["files_sha256"][filename]
    arm = entry["arm"]
    assert not any(r["event"].startswith("ground_reacquisition_") for r in read(run/"audit.json"))
    decisions = rows(run/"outbound_triplet.jsonl")
    trace = read(run/"steps.json")
    original = {row["call_id"]:row for row in read(run/"global_choices.json")}
    regional = {row["selection_call_id"]:row for row in read(run/"regional_choices.json")}
    local = {row["selection_call_id"]:row for row in read(run/"local_choices.json")}
    initial = read(run/"initial_raw_rgbd_scan_sha256.json")
    with np.load(run/"observed_belief_trace.npz", allow_pickle=False) as saved:
        beliefs = saved["belief"]
    assert len(decisions) == len(original) == len(regional)
    scored_candidates, active_macro_changes = 0, 0
    captures = []
    paid_moves_by_call = {}
    for step in trace:
        if step["selection_call_id"] is not None:
            paid_moves_by_call.setdefault(step["selection_call_id"], []).append(step)

    for decision in decisions:
        call, paid = decision["selection_call_id"], decision["paid_before"]
        native = original[call]
        region = regional[call]
        assert decision["active_arm"] == arm
        assert native["action_id"] == region["paid_before"] == paid
        assert 192-paid == decision["remaining_paid"] == native["inputs"]["remaining_budget"]
        assert decision["packet_sha256"] == (trace[paid-1] if paid else initial)["packet_sha256"]
        assert array_sha(beliefs[paid]) == decision["observed_belief_sha256"]
        assert region["start_pose"] == decision["start_pose"]
        outs = native["outputs"]
        routes = {r["candidate_id"]:r for r in outs["candidates"]}
        parts = {r["candidate_id"]:r for r in outs["score_audit"]}
        active_rank = decision["ranking_candidate_ids_by_arm"][arm]
        actual = decision["actual_candidate_id"]
        assert actual == decision["chosen_candidate_id_by_arm"][arm]
        assert not active_rank or actual is None or active_rank[0] == actual
        assert actual == (outs["selected"] and outs["selected"]["candidate_id"])
        assert {r["candidate_id"] for r in decision["candidate_rows"]} == routes.keys()
        for identifier, score in zip((r["candidate_id"] for r in outs["candidates"]),
                                     outs["scores"][decision["native_score_mode"]], strict=True):
            recorded = next(r for r in decision["candidate_rows"] if r["candidate_id"] == identifier)
            assert score == recorded["native_active_score_by_arm"][arm]
        for row in decision["candidate_rows"]:
            identifier = row["candidate_id"]
            route, part = routes[identifier], parts[identifier]
            assert all(route[key] == row[key] for key in ("pose", "outbound_states", "outbound_actions",
                                                         "return_states", "return_actions", "outbound_cost", "return_cost"))
            assert row["roundtrip_cost"] == route["cost"] <= decision["remaining_paid"]
            assert row["outbound_cost"] == len(row["outbound_actions"]) and row["return_cost"] == len(row["return_actions"])
            assert route["outbound_states"][0] == decision["start_pose"] and route["outbound_states"][-1] == row["pose"]
            assert row["surface_reobservation_proxy_m2"] == part["quality_total_proxy"]
            assert row["posterior"] == part["gain_posterior"]
            gains = row["gain_m2_by_arm"]
            numbers = row.get("regional_score_by_arm", row["native_active_score_by_arm"])
            assert scores_agree(numbers["C"]-numbers["B"], row["surface_reobservation_proxy_m2"])
            assert scores_agree(numbers["B"]-numbers["A"], gains["B"]-gains["A"])
            assert scores_agree(gains["C"], part["common_total_proxy"])
        inspect_predictions(run, captures, manifest, decision, beliefs)
        scored_candidates += len(routes)
        check = paid_moves_by_call.get(call)
        if check:
            assert all(move["active_candidate_id"] == actual for move in check)
            assert all(move["guard_allowed"] for move in check)
            active_macro_changes += 1
        if call in local:
            bound = local[call]
            assert actual == bound["global_candidate_id"]
            assert bound["paid_before"] == paid and bound["packet_sha256"] == decision["packet_sha256"]
            assert bound["same_global_target"] == routes[actual]["pose"]
            if check:
                assert bound["selected_outbound_states"][0] == decision["start_pose"]
    return {"status":"passed", "arm":arm, "layout":entry["layout"],
            "source_run":str(run), "paid":len(trace), "scored_calls":len(decisions),
            "candidate_rows_checked":scored_candidates, "paid_route_dispatches_linked":active_macro_changes,
            "archived_predictions":captures}


def witness_audit(first_divergences, entries):
    audits = []
    data = read(first_divergences)
    for pair in data["pairs"]:
        scored = pair["first_scored_route_difference"]
        if scored is None:
            continue
        layout = pair["layout"]
        call, paid = scored["selection_call_id"], scored["paid_before"]
        left, right = pair["contrast"].split("-")
        outcome = {}
        for arm in (left, right):
            run = Path(entries[layout, arm]["run_path"])
            sidecar, = [r for r in rows(run/"outbound_triplet.jsonl") if r["selection_call_id"] == call]
            assert sidecar["paid_before"] == paid
            assert all(sidecar[key] == scored[key] for key in
                       ("packet_sha256", "observed_belief_sha256", "candidate_rows", "chosen_candidate_id_by_arm"))
            trace = read(run/"steps.json")
            selected = sidecar["actual_candidate_id"]
            native_path = [r for r in trace if r["selection_call_id"] == call]
            local_routes = [r for r in read(run/"local_choices.json") if r["selection_call_id"] == call]
            actual = [{"paid":r["step"], "pose":actual_pose(r), "action":r["action"],
                       "depth_values_sha256":r["depth_values_sha256"], "collision":r["collision"]} for r in native_path]
            assert not actual or all(r["active_candidate_id"] == selected for r in native_path)
            outcome[arm] = {"candidate_id":selected, "actual_paid_route":actual,
                            "selected_local_outbound_states":local_routes[0]["selected_outbound_states"] if local_routes else []}
        audits.append({"layout":layout, "contrast":pair["contrast"], "shared_scored_paid":paid,
                       "selection_call_id":call, "actual_paths":outcome})
    return audits


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("original","holdout"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    phase = ROOT/"execution"/args.cohort/"phase_receipt.json"
    entries = {(row["layout"],row["arm"]):row for row in read(phase)["episodes"]}
    assert len(entries) == 12
    results = [validate_run(entry) for entry in entries.values()]
    divergence = ROOT/"results"/args.cohort/"first_divergence.json"
    witnesses = witness_audit(divergence, entries) if divergence.is_file() else None
    with args.out.open("x") as f:
        json.dump({"schema":"nso.ras.outbound.ablation.closed_loop_audit.v1","phase_receipt_sha256":sha(phase),
                   "first_divergence_sha256":sha(divergence) if divergence.exists() else None,
                   "runs":results,"same_state_witness_routes":witnesses},f,indent=2,allow_nan=False)
        f.write("\n")
    print(f"Audited {len(results)} {args.cohort} registered runs and {len(witnesses or [])} same-state witness routes")


if __name__=="__main__":
    main()
