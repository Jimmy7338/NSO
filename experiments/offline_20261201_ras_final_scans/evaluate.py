#!/usr/bin/env python3
"""Verify native action-96 observations and report the registered paired matrix."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib.util
import json
import os
from pathlib import Path
from statistics import fmean
import sys

from study import ARMS, FREEZE, MEASUREMENT, PROTOCOL, ROOT, RUNS, before_deadline, deadline, read, require, sha, verify, write

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

PRIMARY = 96
METRICS = ("F1_scene_05cm", "C_free")
CONTRASTS = (("C", "B"), ("B", "A"), ("C", "A"))
DEFAULT_OUTPUT = ROOT / "results" / "formal"
COLUMNS = ("source_floor", "layout", "start_pose", "seed", "arm", "worker_status", "native_stop_reason",
           "actual_termination_paid", "last_paid_motion", "last_verified_paid_lower_bound", "returned_to_anchor_pose",
           "departed_anchor_cell", "executed_return_actions",
           "simulated_collisions", "p96_available", "p96_missing_reason", *METRICS, "run_path",
           "result_path", "p96_checkpoint_path")


def load_measurement():
    spec = importlib.util.spec_from_file_location("nso_ras_scanned_measurement", MEASUREMENT)
    previous = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = previous
    spec.loader.exec_module(previous)
    weighted, metric = previous.measurement_engine()
    return previous, weighted, metric


def write_csv(path, rows, required=()):
    columns = list(dict.fromkeys((*required, *(key for row in rows for key in row))))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def sealed_study():
    freeze, protocol = read(FREEZE), read(PROTOCOL)
    phase_path = RUNS / "phase_receipt.json"
    phase = read(phase_path)
    freeze_sha = sha(FREEZE)
    require(freeze["phase"] == phase["phase"] == "formal" and phase["freeze_sha256"] == freeze_sha
            and freeze["protocol_sha256"] == sha(PROTOCOL)
            and phase["hard_deadline_unix_s"] == freeze["hard_deadline_unix_s"] == deadline(protocol)
            and freeze["primary_paid"] == protocol["main_paid"] == PRIMARY,
            "The request, fixed-clock protocol and final phase receipt disagree")
    for category in ("actor_files", "evaluator_files", "validation_dependencies_sha256"):
        verify(freeze[category])
    starts = {row["layout"]: row for row in freeze["starts"]}
    jobs = {(row["layout"], row["arm"]): row for row in freeze["jobs"]}
    runs = {(row["layout"], row["arm"]): row for row in phase["episodes"]}
    require(len(jobs) == len(runs) == len(freeze["jobs"]) == len(phase["episodes"])
            and set(jobs) == set(runs) == {(start, arm) for start in starts for arm in ARMS}
            and all(sum(r["source_floor"] == floor for r in starts.values()) == freeze["starts_per_floor"]
                    for floor in {r["source_floor"] for r in starts.values()}),
            "The final phase receipt must account for all registered starts and arms exactly once")
    for key, job in jobs.items():
        entry = runs[key]
        require(entry["freeze_sha256"] == freeze_sha and all(entry[k] == v for k, v in job.items())
                and ((entry["exit_code"] == 0) == (entry["status"] == "completed")),
                f"Final attempt provenance mismatch for {key}")
    return freeze, starts, runs, phase_path


def checked_run_path(row):
    path = row["run_path"]
    if path is None:
        require(row["status"] == "deadline_not_started", f"Missing native output path in {row}")
        return None
    run = Path(path)
    require(run.name == "run" and run.parent.name in {"attempt_001", "attempt_002"}
            and run.parent.parent == RUNS / row["layout"] / row["arm"], f"Run path outside registration {run}")
    result = row["result_path"]
    if result:
        require(Path(result).parent == run and sha(result) == row["result_sha256"],
                f"Mismatched native result digest or directory {result}")
    return run


def exact_measurement(measured, checkpoint, provenance):
    require(measured["actual_paid"] == PRIMARY, f"Changed primary clock {checkpoint}")
    return {"p96_available": True, "p96_missing_reason": None,
            **{key: measured[key] for key in (*METRICS, "p_scene_05cm", "r_scene_05cm", "correct_free_cells")},
            "p96_checkpoint_path": str(checkpoint), "p96_checkpoint_sha256": sha(checkpoint),
            "p96_packet_sha256": measured["packet_sha256"], "p96_provenance": provenance}


def completed(row, worker, run, source, frozen, weighted, metric):
    import numpy as np

    manifest, manifest_sha = weighted.engine.verify_manifest(run, "manifest.json")
    initial = source["initial"]
    require(manifest_sha == worker["result_sha256"] and manifest["status"] == "completed_execution"
            and (manifest["layout"], manifest["arm"], manifest["actual_scene_seed"]) ==
                (worker["layout"], worker["arm"], worker["seed"])
            and manifest["initial_packet_sha256"] == initial["initial_packet_sha256"]
            and manifest["initial_owner_sha256"] == initial["initial_owner_sha256"]
            and manifest["runner_freeze_sha256"] == worker["freeze_sha256"]
            and manifest["source_protocol_sha256"] == frozen["protocol_sha256"]
            and manifest["cold_started_at_paid_zero"] and manifest["actual_closed_loop"]
            and not manifest["forced_route_or_goal"] and not manifest["evaluator_inputs_read_by_actor"]
            and (manifest["global_mode"], manifest["local_mode"]) == ("G", "S")
            and manifest["regional_enabled"] and manifest["study_prior"] == worker["prior"]
            and all(manifest[key] == value for key, value in frozen["local_auxiliary_weights"].items())
            and manifest["native_budget"] == frozen["budget"], f"Changed runtime registration in {run}")
    trace = read(run / "steps.json")
    weighted.native.verify_trace(trace, initial, frozen["budget"], manifest)
    weighted.native.verify_action_guard(trace, frozen["budget"])
    raw = read(run / "initial_raw_rgbd_scan_sha256.json")
    require(raw["step"] == 0 and raw["packet_sha256"] == initial["initial_packet_sha256"],
            f"Cold packet proof absent in {run}")
    stop = read(run / "runtime_summary.json")["termination"]
    final = [*trace[-1]["position"], trace[-1]["heading"]] if trace else initial["anchor"]
    paid = len(trace)
    require(paid == stop["final_action_id"] == manifest["paid_actions"]
            and manifest["final_pose"] == final and manifest["observed_native_termination"] == stop
            and manifest["returned"] == stop["returned_to_anchor"] == (final == initial["anchor"]),
            f"Actual closure, final pose and anchor disagree in {run}")
    row.update(actual_termination_paid=paid, native_stop_reason=stop["reason"], end_pose=final,
               last_paid_motion=trace[-1]["action"] if trace else None,
               departed_anchor_cell=any(row["position"] != initial["anchor"][:2] for row in trace),
               executed_return_actions=sum(row["phase_before_action"] == "return" for row in trace),
               returned_to_anchor_pose=manifest["returned"], simulated_collisions=manifest["collisions"])
    weighted.verify_pool(run, manifest, initial, trace)
    name = f"paid_{PRIMARY}"
    checkpoint = run / name / "checkpoint.json"
    measured, _ = weighted.native.evaluate_snapshot(run, name, manifest, initial, trace, source, metric)
    if measured["status"] == "unavailable":
        require(paid < PRIMARY and measured["actual_paid"] == paid and measured["requested_paid"] == PRIMARY,
                f"Missing p96 despite native reaching the fixed clock in {run}")
        row["p96_missing_reason"] = f"native_stop_before_96:{stop['reason']}"
        return
    with np.load(run / "observed_belief_trace.npz", allow_pickle=False) as history:
        ticks, beliefs = history["paid"], history["belief"]
        require(np.array_equal(ticks, np.arange(paid + 1)) and beliefs.shape == (paid + 1, *initial["shape"])
                and np.isin(beliefs, (-1, 0, 1)).all()
                and int(np.count_nonzero((beliefs[PRIMARY] == 0) & source["reachable"])) ==
                    measured["correct_free_cells"], f"Native p96 belief differs from observed history in {run}")
    row.update(exact_measurement(measured, checkpoint, "native_contiguous_trace"))


def verify_scoring(row, run, arm):
    """Check that the named score actually selected every logged native goal."""
    decisions = read(run / "global_choices.json")
    receipt = run / "scoring_triplet.jsonl"
    with receipt.open() as stream:
        triplets = [json.loads(line) for line in stream]
    selected = 0
    for native, scored in zip(decisions, triplets, strict=True):
        choice = native["outputs"]["selected"]
        native_id = choice["candidate_id"] if choice else None
        require(scored["active_arm"] == arm and not scored["archived_decision_shadow"]
                and scored["selection_call_id"] == native["call_id"]
                and scored["paid_before"] == native["action_id"]
                and scored["actual_candidate_id"] == scored["chosen_candidate_id_by_arm"][arm] == native_id,
                f"The formal native choice diverged from its frozen arm at {run}")
        for candidate in scored["candidate_rows"]:
            scores = candidate["gain_m2_by_arm"]
            require(scores["A"] == candidate["outbound_gain_m2"]
                    and scores["B"] == scores["A"] + candidate["published_tsdf_proxy_m2"]
                    and scores["C"] == scores["A"] + candidate["surface_reobservation_proxy_m2"]
                    and scores == candidate["native_active_score_by_arm"]
                    and scores == candidate.get("regional_score_by_arm", scores),
                    f"A formal candidate incorporated an off-protocol score term at {run}")
        selected += native_id is not None
    row.update(global_score_calls=len(triplets), dispatched_global_goals=selected,
               scoring_log_path=str(receipt), scoring_log_sha256=sha(receipt))


def interrupted(row, worker, run, source, frozen, weighted, metric):
    capture = worker["preserved_checkpoints"].get(str(PRIMARY))
    if capture is None:
        return
    checkpoint = run / f"paid_{PRIMARY}" / "checkpoint.json"
    cutoff = frozen["hard_deadline_unix_s"]
    require(str(checkpoint) == capture["path"] and capture["actual_paid"] == PRIMARY
            and before_deadline(checkpoint, cutoff) and sha(checkpoint) == capture["sha256"],
            f"Interrupted-run checkpoint receipt changed at {checkpoint}")
    cold = source["initial"]
    attempt = read(checkpoint.parent.parent / "attempt.json")
    require(attempt["runner_freeze_sha256"] == worker["freeze_sha256"]
            and attempt["source_protocol_sha256"] == frozen["protocol_sha256"]
            and attempt["initial_packet_sha256"] == cold["initial_packet_sha256"]
            and attempt["initial_owner_sha256"] == cold["initial_owner_sha256"]
            and attempt["initial_pose"] == cold["anchor"], f"Unregistered cold packet at {checkpoint}")
    receipt = read(checkpoint)
    require(receipt["status"] == "captured" and receipt["outcome"] == "paid_diagnostic_checkpoint"
            and receipt["requested_paid"] == receipt["actual_paid"] == PRIMARY
            and set(receipt["files_sha256"]) == {"native_mesh.ply", "belief.npz"},
            f"No exact primary observation at {checkpoint}")
    mesh, belief = checkpoint.parent / "native_mesh.ply", checkpoint.parent / "belief.npz"
    for file in (mesh, belief):
        require(before_deadline(file, cutoff) and sha(file) == receipt["files_sha256"][file.name],
                f"Interrupted-run snapshot changed or was written late at {file}")
    measured, _ = weighted.engine.evaluate_verified_snapshot(mesh, belief, receipt, source, metric)
    row.update(exact_measurement(measured | receipt, checkpoint, "captured_before_interruption"))


def evaluate_run(worker, start, source, frozen, weighted, metric):
    row = {k: worker[k] for k in ("source_floor", "layout", "start_pose", "seed", "arm", "run_path", "result_path",
                                  "result_sha256", "last_verified_paid_lower_bound")}
    row |= {"start_index": start["start_index"], "worker_status": worker["status"], "p96_available": False,
            "p96_missing_reason": worker["status"], "actual_termination_paid": None, "native_stop_reason": None,
            "simulated_collisions": None, "returned_to_anchor_pose": None, "exit_code": worker["exit_code"],
            "ref_mask_sha256": source["mask_array_sha256"], "ref_samples_sha256": source["reference_samples_sha256"],
            "reachable_reference_cells": int(source["reachable"].sum())}
    try:
        run = checked_run_path(worker)
        if worker["status"] == "completed":
            verify_scoring(row, run, worker["arm"])
            completed(row, worker, run, source, frozen, weighted, metric)
        else:
            if worker["result_path"]:
                row["worker_error"] = read(worker["result_path"]).get("error")
            interrupted(row, worker, run, source, frozen, weighted, metric)
    except (OSError, ValueError, KeyError, AssertionError, TypeError, RuntimeError) as error:
        # A corrupt measurement is reported missing, preserving the assigned run.
        row["p96_missing_reason"] = "evaluation_verification_failure"
        row["verification_error"] = repr(error)
    print(row["layout"], row["arm"], row["worker_status"], row["actual_termination_paid"],
          "p96" if row["p96_available"] else row["p96_missing_reason"], flush=True)
    return row


def aggregate(episodes):
    registered = defaultdict(dict)
    for row in episodes:
        registered[row["source_floor"]].setdefault(row["layout"], {})[row["arm"]] = row
    start_pairs, floor_pairs = [], []
    for floor, starts in registered.items():
        for left, right in CONTRASTS:
            contrast = f"{left}-{right}"
            matches = []
            for layout, parts in starts.items():
                a, b = parts[left], parts[right]
                both = a["p96_available"] and b["p96_available"]
                match = {"source_floor": floor, "layout": layout, "start_index": a["start_index"],
                         "contrast": contrast, "paired_p96": both, "left_run_path": a["run_path"],
                         "right_run_path": b["run_path"], "left_missing": a["p96_missing_reason"],
                         "right_missing": b["p96_missing_reason"]}
                for key in METRICS:
                    match[f"left_{key}"] = a.get(key)
                    match[f"right_{key}"] = b.get(key)
                    match[f"delta_{key}"] = a[key] - b[key] if both else None
                matches.append(match)
            paired = [entry for entry in matches if entry["paired_p96"]]
            arm_available = {arm: sum(parts[arm]["p96_available"] for parts in starts.values()) for arm in ARMS}
            outcome = {"source_floor": floor, "contrast": contrast, "registered_starts": len(starts),
                       "paired_starts": len(paired), "matched_start_ids": [entry["layout"] for entry in paired],
                       "left_available_starts": arm_available[left], "right_available_starts": arm_available[right]}
            for key in METRICS:
                for prefix in ("left", "right", "delta"):
                    field = f"{prefix}_{key}"
                    outcome[field] = fmean(entry[field] for entry in paired) if paired else None
            start_pairs.extend(matches)
            floor_pairs.append(outcome)
    totals = {}
    for left, right in CONTRASTS:
        name = f"{left}-{right}"
        valid = [entry for entry in floor_pairs if entry["contrast"] == name and entry["paired_starts"]]
        totals[name] = {"registered_floors": len(registered), "matched_floors": len(valid),
                        "registered_starts": len(episodes) // len(ARMS),
                        "matched_starts": sum(row["paired_starts"] for row in valid),
                        **{f"mean_delta_{key}": fmean(row[f"delta_{key}"] for row in valid) if valid else None
                           for key in METRICS}}
    return start_pairs, floor_pairs, totals


def percent(value, delta=False):
    if value is None:
        return "缺失"
    return f"{value * 100:+.2f} pp" if delta else f"{value * 100:.2f}%"


def format_report(episodes, paired, summary):
    report = ["# RAS 投稿前扫描场景仿真", "",
              f"按登记清单运行 {summary['registered_floors']}/{summary['target_floor_count']} 个此前未参与开发的"
              f"扫描楼层，共 {summary['registered_runs']} 个方法与起点组合。"
              f"共有 {summary['p96_available']}/{summary['registered_runs']} 轮保留了第 96 个付费动作完成时的有效观测。"
              "每个转向、平移和返程动作均按冻结共用规则计费。", "",
              "A 为去程覆盖，B 在 A 上叠加公开方法的 TSDF 重建收益移植，C 在 A 上叠加本文已测表面重观测收益。"
              "三种评分共用候选生成、传感器、地图融合、底层动作规则和返程规则。", "",
              "## 逐起点运行", "",
              "| 楼层 | 起点 | 策略 | 第 96 步表面 F1 | 第 96 步自由空间覆盖 | 终止动作数（末次动作） | 返回原始位姿 | 模拟碰撞数 | 终止／缺失原因 |",
              "|---|---|---|---:|---:|---:|---|---:|---|"]
    for row in episodes:
        reason = row["native_stop_reason"] or row["worker_status"]
        if row["p96_missing_reason"] and row["p96_missing_reason"] != reason:
            reason += f" / {row['p96_missing_reason']}"
        terminal = row["actual_termination_paid"]
        if terminal is None:
            lower = row["last_verified_paid_lower_bound"]
            terminal = "缺失" if lower is None else f"缺失（记录至少 {lower} 步）"
        elif row.get("last_paid_motion"):
            terminal = f"{terminal}（{row['last_paid_motion']}）"
        returned = {None: "缺失", False: "否", True: "是"}[row["returned_to_anchor_pose"]]
        if row["returned_to_anchor_pose"] and not row["departed_anchor_cell"]:
            returned = "未离开起点格"
        collisions = row["simulated_collisions"]
        report.append(f"| {row['source_floor']} | {row['start_index']} | {row['arm']} | "
                      f"{percent(row.get('F1_scene_05cm'))} | {percent(row.get('C_free'))} | "
                      f"{terminal} | {returned} | {'缺失' if collisions is None else collisions} | {reason} |")
    report += ["", "## 逐楼层配对差", "",
               "每个对照只使用同起点、两种策略均有合格第 96 步观测的配对。楼层内对可用起点等权，"
               "跨楼均值对可计算楼层等权。分母保留所有登记起点。", "",
               "| 楼层 | 对照 | 有效起点 / 登记 | F1 差值 | 自由空间覆盖率差值 |",
               "|---|---|---:|---:|---:|"]
    for row in paired:
        report.append(f"| {row['source_floor']} | {row['contrast']} | {row['paired_starts']}/{row['registered_starts']} | "
                      f"{percent(row['delta_F1_scene_05cm'], True)} | {percent(row['delta_C_free'], True)} |")
    for name, row in summary["equal_floor_weight_contrasts"].items():
        report.append(f"| 等权楼均值（{row['matched_floors']}/{row['registered_floors']} 个楼层） | {name} | "
                      f"{row['matched_starts']}/{row['registered_starts']} | "
                      f"{percent(row['mean_delta_F1_scene_05cm'], True)} | {percent(row['mean_delta_C_free'], True)} |")
    report += ["", "每行运行记录和观测哈希见 [episodes.csv](episodes.csv)。各起点的对应原值见 "
               "[paired_by_start.csv](paired_by_start.csv)，楼层均值和配对分母见 [paired_by_floor.csv](paired_by_floor.csv)。"
               "表面 F1 使用 5 cm 距离阈值。覆盖率为独立参考掩膜内正确观测为空闲的格点比例。", ""]
    return "\n".join(report)


def evaluate(output):
    freeze, starts, runs, phase_path = sealed_study()
    output.mkdir(parents=True, exist_ok=False)
    episodes = []
    if starts:
        previous, weighted, metric = load_measurement()
        root = Path(freeze["scene_root"])
        for layout, start in starts.items():
            reference = previous.frozen_reference(root, layout, freeze, weighted)
            episodes.extend(evaluate_run(runs[layout, arm], start, reference, freeze, weighted, metric) for arm in ARMS)
    by_start, by_floor, totals = aggregate(episodes)
    facts = {
        "primary_paid": PRIMARY, "target_floor_count": freeze["target_floor_count"],
        "registered_floors": len({row["source_floor"] for row in starts.values()}), "registered_starts": len(starts),
        "registered_runs": len(runs), "p96_available": sum(row["p96_available"] for row in episodes),
        "p96_missing_by_reason": dict(Counter(row["p96_missing_reason"] for row in episodes if not row["p96_available"])),
        "native_terminal_receipts": sum(row["actual_termination_paid"] is not None for row in episodes),
        "returned_native": sum(row["returned_to_anchor_pose"] is True for row in episodes),
        "returned_after_departure": sum(row["returned_to_anchor_pose"] is True and row["departed_anchor_cell"]
                                        for row in episodes),
        "observed_native_collision_count": sum(row["simulated_collisions"] or 0 for row in episodes),
        "verification_failure_count": sum("verification_error" in row for row in episodes),
        "freeze_sha256": sha(FREEZE), "phase_receipt_path": str(phase_path), "phase_receipt_sha256": sha(phase_path),
        "evaluator_sha256": sha(Path(__file__)), "measurement_library_sha256": sha(MEASUREMENT),
        "hard_deadline_unix_s": freeze["hard_deadline_unix_s"], "equal_floor_weight_contrasts": totals,
    }
    write_csv(output / "episodes.csv", episodes, COLUMNS)
    write_csv(output / "paired_by_start.csv", by_start, ("source_floor", "layout", "start_index", "contrast", "paired_p96"))
    write_csv(output / "paired_by_floor.csv", by_floor, ("source_floor", "contrast", "registered_starts", "paired_starts"))
    write(output / "summary.json", facts)
    (output / "RESULTS_ZH.md").write_text(format_report(episodes, by_floor, facts), encoding="utf-8")
    print(f"Verified {facts['p96_available']} exact primary snapshots from {facts['registered_runs']} registered runs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    evaluate(parser.parse_args().output.resolve())
