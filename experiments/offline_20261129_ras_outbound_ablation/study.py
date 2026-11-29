#!/usr/bin/env python3
"""Freeze the original and holdout cohorts and supervise exact native reruns."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "region_independent_floors_20261123"
OLD_SCENES = BASE / "scenes"
GATE = ROOT / "validation/SAME_STATE.json"
GATE_PROGRAM = ROOT / "validation/same_state.py"
POLICY = ROOT / "outbound_scoring.py"
PROTOCOL = ROOT / "PROTOCOL.json"
COHORTS = ("original", "holdout")
ARMS = ("A", "B", "C")
SETTINGS = ("budget", "capture_paid", "local_auxiliary_weights", "local_route_invariants")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def require(condition, cause):
    if not condition:
        raise ValueError(cause)


def verify(files):
    for path, digest in files.items():
        require(sha(path) == digest, f"Frozen input changed: {path}")


def fingerprints(paths):
    return {str(path.resolve()): sha(path) for path in sorted(set(paths))}


def freeze_path(cohort):
    return ROOT / f"{cohort.upper()}_FREEZE.json"


def execution_path(cohort):
    return ROOT / "execution" / cohort


def original_settings(data):
    return {key: data[key] for key in SETTINGS}


def outside_old_scenes(data):
    return {name: digest for name, digest in data.items()
            if not Path(name).is_relative_to(OLD_SCENES)}


def scene_contract(cohort, protocol, original):
    scene_root = OLD_SCENES if cohort == "original" else ROOT / "holdout_scenes"
    actor_ledger = scene_root / "actor_freeze_holdout.json"
    evaluator_ledger = scene_root / "evaluator_freeze_holdout.json"
    actor, evaluator = read(actor_ledger), read(evaluator_ledger)
    require(actor["layouts"] == evaluator["layouts"] and actor["budget"] == evaluator["budget"] == protocol["budget"],
            "Scene actor and evaluation ledgers have different starts or paid budgets")
    require(actor["actors_run"] == evaluator["actors_run"] == 0 and actor["policy_calls"] == evaluator["policy_calls"] == 0,
            "Scene preparation includes a policy outcome")
    layouts = [row["layout"] if isinstance(row, dict) else row for row in actor["layouts"]]
    require(len(layouts) == len(set(layouts)) == 4, "Expected four distinct registered starts")
    if cohort == "original":
        require(layouts == protocol["original_layouts"], "Changed original floor order or identity")
        files = {key: original[key] for key in ("actor_initial_files", "actor_files", "simulator_only_files", "evaluator_files")}
    else:
        require(set(layouts).isdisjoint(protocol["original_layouts"])
                and actor["evaluated_source_floor_count"] == protocol["holdout_source_floor_count"],
                "Holdout cohort must use four new starts from two source floors")
        source_floors = Counter(row["source_floor"] for row in actor["layouts"])
        require(len(source_floors) == protocol["holdout_source_floor_count"]
                and set(source_floors.values()) == {2},
                "Inconsistent registered holdout source floor identities")
        inputs = {scene_root / "scene.py"}
        for layout in layouts:
            directory = scene_root / "prepared" / layout
            inputs.update(directory / file for file in ("initial_state.json", "initial_frame.npz", "initial_scan.npz"))
        files = {
            "actor_initial_files": fingerprints(inputs),
            "actor_files": outside_old_scenes(original["actor_files"]) | actor["files_sha256"] | fingerprints(inputs),
            "simulator_only_files": actor.get("simulator_only_collision_cache_sha256", {}),
            "evaluator_files": outside_old_scenes(original["evaluator_files"]) | evaluator["files_sha256"],
        }
    for layout in layouts:
        cold = scene_root / "prepared" / layout / "initial_state.json"
        data = read(cold)
        require(data["layout"] == layout and data["scene_id"] == f"same-goal-holdout-{layout}"
                and data["paid_actions"] == data["policy_select_calls"] == 0
                and data["stop_budget"] == data["actual_config"]["max_steps"] == protocol["budget"],
                f"Native cold-start mismatch: {layout}")
    files["actor_files"] |= fingerprints([actor_ledger])
    files["evaluator_files"] |= fingerprints([evaluator_ledger])
    return scene_root, layouts, files, {str(actor_ledger): sha(actor_ledger), str(evaluator_ledger): sha(evaluator_ledger)}


def seal(cohort):
    require(not execution_path(cohort).exists(), "Freeze before creating any scheduled run")
    protocol = read(PROTOCOL)
    source_freeze = BASE / "FORMAL_FREEZE.json"
    original = read(source_freeze)
    require(original_settings(protocol) == original_settings(original) and tuple(protocol["arms"]) == ARMS,
            "New study changed the inherited paid budget or local scorer invariants")
    validation = read(GATE)
    require(validation["status"] == "pass" and validation["policy_sha256"] == sha(POLICY)
            and validation["verifier_sha256"] == sha(GATE_PROGRAM)
            and validation["source_freeze_sha256"] == sha(source_freeze),
            "Same observed-state verification has not passed for the exact actor and source")
    slice_paths = [ROOT / "runner.py", Path(__file__), PROTOCOL, POLICY, GATE, GATE_PROGRAM]
    hashes = fingerprints(slice_paths)
    scene_root, layouts, files, scene_ledgers = scene_contract(cohort, protocol, original)
    files["actor_files"] |= hashes
    for kind, scope in files.items():
        if kind in ("actor_files", "simulator_only_files"):
            require(not any("evaluator_references" in Path(name).parts or "evaluator_truth" in name for name in scope),
                    f"Independent evaluation geometry entered the {kind} set")
        verify(scope)
    if cohort == "holdout":
        first = read(freeze_path("original"))
        require(first["protocol_sha256"] == hashes[str(PROTOCOL)] and first["same_state_validation_sha256"] == hashes[str(GATE)]
                and first["actor_files"][str(POLICY)] == hashes[str(POLICY)] and first["actor_files"][str(ROOT / "runner.py")] == hashes[str(ROOT / "runner.py")],
                "Holdout relies on a different policy, runner, protocol or same-state validation")
    jobs = [{"layout": layout, "arm": arm, "prior": "S", "regional_enabled": True, "literal": True,
             "repair": {"target": True, "outbound": True}}
            for layout in layouts for arm in ARMS]
    record = original_settings(protocol) | files | {
        "schema": protocol["schema"], "phase": cohort, "frozen_unix_s": time.time(),
        "base_commit": protocol["base_commit"], "archived_actor_source_commit": original["base_commit"],
        "source_actor_freeze_sha256": sha(source_freeze),
        "protocol_relative": PROTOCOL.name, "protocol_sha256": hashes[str(PROTOCOL)],
        "same_state_validation_path": str(GATE), "same_state_validation_sha256": hashes[str(GATE)],
        "scene_root": str(scene_root), "scene_ledgers_sha256": scene_ledgers, "layouts": layouts, "jobs": jobs,
    }
    path = freeze_path(cohort)
    write(path, record)
    print(f"Frozen {cohort} {len(jobs)} native runs, {sha(path)}", flush=True)


def supervisor(cohort):
    spec = importlib.util.spec_from_file_location("nso_three_arm_supervisor", BASE / "study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT, module.FREEZE, module.RUNS = ROOT, freeze_path(cohort), execution_path(cohort)
    return module


def run(cohort, workers):
    require(all(freeze_path(name).is_file() for name in COHORTS),
            "Both cohorts must be sealed before any scheduled episode")
    if cohort == "holdout":
        require((execution_path("original")/"phase_receipt.json").is_file(),
                "Finish the original scheduled attempts before the holdout")
    frozen = read(freeze_path(cohort))
    require(frozen["phase"] == cohort and frozen["protocol_sha256"] == sha(PROTOCOL)
            and frozen["same_state_validation_sha256"] == sha(GATE) and read(GATE)["status"] == "pass",
            "Cannot run against changed cohort, protocol or same-state gate")
    supervisor(cohort).run(workers)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("seal", "run"))
    cli.add_argument("--cohort", required=True, choices=COHORTS)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if args.command == "seal":
        seal(args.cohort)
    else:
        run(args.cohort, args.workers)


if __name__ == "__main__":
    main()
