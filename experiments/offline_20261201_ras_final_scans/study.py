#!/usr/bin/env python3
"""Seal and supervise the scanned-floor comparison under one wall-clock deadline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "ras_outbound_ablation_20261129"
SCENES = ROOT / "holdout_scenes"
RUNS = ROOT / "execution" / "formal"
FREEZE = ROOT / "FORMAL_FREEZE.json"
PROTOCOL = ROOT / "PROTOCOL.json"
MEASUREMENT = ROOT.parent / "external_autonomous_reacquisition_20261126" / "evaluate.py"
SCORE = ROOT / "final_scoring.py"
SCORE_GATE = ROOT / "validation" / "SAME_STATE.json"
SCANNED_SCORE_GATE = ROOT / "validation" / "scanned_smoke_receipt.json"
COLLISION_GATE = ROOT / "validation" / "COLLISIONS.json"
EXECUTION_ADAPTER = ROOT / "common_execution.py"
ARMS = ("A", "B", "C")
SETTINGS = ("budget", "capture_paid", "local_auxiliary_weights", "local_route_invariants")
SAFE_KEY = re.compile(r"^[0-9A-Za-z_][0-9A-Za-z_-]*$")
OLD_STUDY_ROOTS = (PREVIOUS, ROOT.parent / "region_independent_floors_20261123" / "scenes")
DEADLINE_MISSING_CODE = -124
INFRASTRUCTURE_MISSING_CODE = -125


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    sibling = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with sibling.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    sibling.replace(path)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(mapping):
    for path, expected in mapping.items():
        require(sha(path) == expected, f"Frozen input changed: {path}")


def fingerprints(paths):
    return {str(path.resolve()): sha(path) for path in sorted(set(paths))}


def utc_epoch(timestamp):
    return datetime.fromisoformat(timestamp).timestamp()


def deadline(protocol):
    cutoff = utc_epoch(protocol["hard_deadline_utc"])
    require(cutoff - utc_epoch(protocol["study_started_utc"]) == 48 * 3600
            and cutoff == utc_epoch(protocol["hard_deadline_asia_shanghai"]),
            "The wall-clock limit must match both registered timestamps and span exactly 48 hours")
    return cutoff


def inherited_shared(mapping):
    return {name: value for name, value in mapping.items()
            if not any(Path(name).is_relative_to(old) for old in OLD_STUDY_ROOTS)}


def scene_contract(protocol, parent):
    actor_path = SCENES / "actor_freeze_holdout.json"
    evaluator_path = SCENES / "evaluator_freeze_holdout.json"
    manifest_path = SCENES / "FORMAL_SCENE_MANIFEST.json"
    actor, evaluator, manifest = map(read, (actor_path, evaluator_path, manifest_path))
    require(actor["layouts"] == evaluator["layouts"]
            and actor["budget"] == evaluator["budget"] == manifest["budget_paid_actions"] == protocol["budget"]
            and actor["main_paid"] == evaluator["main_paid"] ==
                manifest["primary_paid_action_checkpoint"] == protocol["main_paid"],
            "Actor, evaluator and scene manifest disagree on the native scene roster or budget")
    require(actor["actors_run"] == evaluator["actors_run"] == actor["policy_calls"]
            == evaluator["policy_calls"] == manifest["admission_actor_calls"]
            == manifest["paid_actions_during_scene_selection"] == 0,
            "Formal scene selection included a policy outcome")
    starts = actor["layouts"]
    layouts = [row["layout"] for row in starts]
    floor_count = Counter(row["source_floor"] for row in starts)
    require(len(layouts) == len(set(layouts)) == manifest["registered_distinct_start_count"]
            and len(floor_count) <= protocol["target_scanned_floors"]
            and all(count == protocol["starts_per_floor"] for count in floor_count.values())
            and all(SAFE_KEY.fullmatch(layout) for layout in layouts),
            "The registered cohort must contain different starts, two per available scanned floor")
    floor_manifest = {row["id"]: row for row in manifest["floors"]}
    require(len(floor_manifest) == len(manifest["floors"]) == manifest["unseen_native_scan_count"]
            and set(floor_manifest) == floor_count.keys()
            and all(row["fresh_independent_floor"] is True for row in floor_manifest.values()),
            "A previously used or undocumented geometry entered the unseen-floor registry")
    for floor, row in floor_manifest.items():
        scheduled = [start for start in starts if start["source_floor"] == floor]
        recorded = row["starts"]
        require(len(recorded) == len(scheduled) and all(
            a["layout"] == b["layout"] and a["anchor"] == b["anchor"] and a["seed"] == b["seed"]
            for a, b in zip(scheduled, recorded, strict=True)), f"Unmatched formal start registration for {floor}")
        require(len({tuple(a["anchor"][:2]) for a in scheduled}) == len(scheduled),
                f"Repeated starting locations in {floor}")
    inputs = {SCENES / "scene.py"}
    for row in starts:
        layout = row["layout"]
        directory = SCENES / "prepared" / layout
        inputs.update(directory / key for key in ("initial_state.json", "initial_frame.npz", "initial_scan.npz"))
        cold = read(directory / "initial_state.json")
        require(cold["layout"] == layout and cold["scene_id"] == f"same-goal-holdout-{layout}"
                and cold["anchor"] == row["anchor"] and cold["seed"] == row["seed"]
                and cold["initial_packet_sha256"] == row["initial_packet_sha256"]
                and cold["initial_owner_sha256"] == row["initial_owner_sha256"]
                and cold["paid_actions"] == cold["policy_select_calls"] == 0
                and cold["stop_budget"] == cold["actual_config"]["max_steps"] == protocol["budget"],
                f"Native cold start mismatches registered input: {layout}")
    offline = inherited_shared(parent["evaluator_files"]) | evaluator["files_sha256"]
    offline |= fingerprints([evaluator_path, manifest_path])
    return starts, {
        "actor_initial_files": fingerprints(inputs),
        "actor_files": inherited_shared(parent["actor_files"]) | actor["files_sha256"] | fingerprints([actor_path, *inputs]),
        "simulator_only_files": actor.get("simulator_only_collision_cache_sha256", {}),
        "evaluator_files": offline,
    }, fingerprints([actor_path, evaluator_path, manifest_path])


def rooted_hashes(entries):
    require(isinstance(entries, dict), "Expected a hash manifest for validated dependencies")
    return {str((ROOT / name).resolve()): digest for name, digest in entries.items()}


def seal():
    require(not RUNS.exists(), "Seal the roster before opening any formal run")
    protocol = read(PROTOCOL)
    cutoff = deadline(protocol)
    require(time.time() < cutoff, "The study deadline elapsed before formal registration")
    parent_path = PREVIOUS / "HOLDOUT_FREEZE.json"
    parent = read(parent_path)
    require(all(protocol[key] == parent[key] for key in SETTINGS) and tuple(protocol["arms"]) == ARMS,
            "The new study must use inherited action budget, checkpoints and local refinement")
    require(protocol["main_paid"] == 96 and protocol["target_scanned_floors"] == 4
            and protocol["starts_per_floor"] == 2, "Unexpected primary clock or study target")
    scoring, collision = read(SCORE_GATE), read(COLLISION_GATE)
    require(scoring["status"] == "pass" and scoring["policy_sha256"] == sha(SCORE),
            "The exact common-state scoring adapter has not passed")
    scanned_smoke = read(SCANNED_SCORE_GATE)
    require(scanned_smoke["status"] == "pass" and scanned_smoke["scorer_sha256"] == sha(SCORE)
            and scanned_smoke["tsdf_port_sha256"] == sha(ROOT / "tsdf_gain.py"),
            "The exact scorer has not passed closed-loop development scan checks")
    execution = collision["execution"]
    require(collision["status"] == "pass" and execution in ("unchanged", "development_validated_adapter"),
            "The archived collision diagnosis and common execution choice are missing")
    code = [ROOT / "runner.py", Path(__file__), PROTOCOL, SCORE]
    if execution == "development_validated_adapter":
        require(collision["adapter_sha256"] == sha(EXECUTION_ADAPTER),
                "Execution adapter differs from the development-validated version")
        code.append(EXECUTION_ADAPTER)
    inputs, files, ledgers = scene_contract(protocol, parent)
    files["evaluator_files"] |= fingerprints([ROOT / "evaluate.py", MEASUREMENT, ROOT / "TSDF_BASELINE.md"])
    scoring_files = rooted_hashes(scoring.get("files_sha256", {}))
    collision_files = rooted_hashes(collision["evidence_sha256"]
                                   | collision["certified_unmodified_action_guard_files_sha256"]
                                   | {collision["archive_freeze_path"]: collision["archive_freeze_sha256"]})
    dependencies = scoring_files | collision_files | fingerprints([SCORE_GATE, COLLISION_GATE])
    verify(dependencies)
    # Only runtime scoring dependencies enter the actor's input manifest.
    files["actor_files"] |= fingerprints(code) | {
        name: value for name, value in scoring_files.items()
        if Path(name).suffix == ".py" and not Path(name).is_relative_to(ROOT / "validation")
    }
    for category, scope in files.items():
        if category in ("actor_files", "simulator_only_files"):
            require(not any("evaluator_references" in Path(name).parts or "evaluator_truth" in name for name in scope),
                    f"Independent assessment data entered the {category} set")
        verify(scope)
    jobs = [{"layout": item["layout"], "source_floor": item["source_floor"], "start_pose": item["anchor"],
             "seed": item["seed"], "arm": arm, "prior": "S", "regional_enabled": True, "literal": True,
             "repair": {"target": True, "outbound": True}}
            for item in inputs for arm in ARMS]
    current = time.time()
    require(current < cutoff, "The study deadline elapsed while checking inputs")
    freeze = {key: protocol[key] for key in SETTINGS} | files | {
        "schema": protocol["schema"], "phase": "formal", "frozen_unix_s": current, "base_commit": protocol["base_commit"],
        "protocol_relative": PROTOCOL.name, "protocol_sha256": sha(PROTOCOL),
        "source_actor_freeze_sha256": sha(parent_path), "hard_deadline_unix_s": cutoff,
        "target_floor_count": protocol["target_scanned_floors"], "starts_per_floor": protocol["starts_per_floor"],
        "primary_paid": protocol["main_paid"], "scene_root": str(SCENES), "scene_ledgers_sha256": ledgers,
        "same_state_validation_path": str(SCORE_GATE), "same_state_validation_sha256": sha(SCORE_GATE),
        "collision_validation_path": str(COLLISION_GATE), "collision_validation_sha256": sha(COLLISION_GATE),
        "execution": execution, "validation_dependencies_sha256": dependencies, "starts": inputs,
        "layouts": [row["layout"] for row in inputs], "jobs": jobs,
    }
    write(FREEZE, freeze)
    print(f"Frozen {len(jobs)} registered runs at {sha(FREEZE)}", flush=True)


def before_deadline(path, cutoff):
    return path.is_file() and path.stat().st_mtime <= cutoff


def partial_output(run, cutoff, frozen_hash):
    """Preserve only already-complete fixed-clock captures and observed progress."""
    launch_receipt = run / "attempt.json"
    if not before_deadline(launch_receipt, cutoff):
        return None, {}
    try:
        if read(launch_receipt)["runner_freeze_sha256"] != frozen_hash:
            return None, {}
    except (OSError, ValueError, KeyError):
        return None, {}
    captured = {}
    for path in run.glob("paid_*/checkpoint.json"):
        if not before_deadline(path, cutoff):
            continue
        try:
            data = read(path)
            if data["status"] != "captured":
                continue
            paid = int(path.parent.name.removeprefix("paid_"))
            require(data["requested_paid"] == data["actual_paid"] == paid and data["files_sha256"],
                    f"Inconsistent saved checkpoint: {path}")
            for name, digest in data["files_sha256"].items():
                part = path.parent / name
                require(part.resolve().is_relative_to(path.parent.resolve())
                        and before_deadline(part, cutoff) and sha(part) == digest,
                        f"Incomplete paid checkpoint: {part}")
        except (OSError, ValueError, KeyError):
            continue
        captured[paid] = {"path": str(path), "sha256": sha(path), "actual_paid": paid}
    heartbeat = run / "heartbeat.json"
    paid_lower_bound = 0
    if before_deadline(heartbeat, cutoff):
        try:
            paid_lower_bound = int(read(heartbeat)["actual_paid"])
        except (OSError, ValueError, KeyError):
            pass
    return max([paid_lower_bound, *captured]), captured


def stop_group(worker):
    try:
        os.killpg(worker.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        return worker.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return worker.wait()


def close_attempt(directory, launch, code, frozen, cut):
    run = directory / "run"
    cutoff = frozen["hard_deadline_unix_s"]
    digest = launch["freeze_sha256"]
    log = directory / "worker.log"
    finished = run / "manifest.json"
    manifest = {}
    if before_deadline(finished, cutoff):
        try:
            manifest = read(finished)
        except (OSError, ValueError):
            pass
    native_exit_code = code
    if manifest.get("runner_freeze_sha256") == digest and manifest.get("status") == "completed_execution":
        result, status, code = finished, "completed", 0
        steps = manifest["paid_actions"]
        captured = {}
    else:
        failed = run / "failure.json"
        result = failed if before_deadline(failed, cutoff) else None
        status = "deadline_interrupted" if cut else "technical_failure"
        code = DEADLINE_MISSING_CODE if cut else code or INFRASTRUCTURE_MISSING_CODE
        steps, captured = partial_output(run, cutoff, digest)
    actor_started = any((run / name).exists() for name in
                        ("start", "attempt.json", "heartbeat.json", "steps.json", "manifest.json"))
    actor_started = actor_started or any(run.glob("paid_*"))
    receipt = launch | {"status": status, "exit_code": code, "observed_exit_unix_s": time.time(),
                        "native_exit_code": native_exit_code,
                        "actor_started": actor_started,
                        "run_path": str(run), "result_path": str(result) if result else None,
                        "result_sha256": sha(result) if result else None,
                        "worker_log_sha256": sha(log) if log.is_file() else None,
                        "last_verified_paid_lower_bound": steps, "preserved_checkpoints": captured}
    write(directory / "exit.json", receipt)
    print(launch["layout"], launch["arm"], directory.name, status, steps, flush=True)
    return receipt


def attempt(job, directory, frozen, frozen_hash):
    current = time.time()
    cutoff = frozen["hard_deadline_unix_s"]
    if current >= cutoff:
        return None
    directory.mkdir()
    out = directory / "run"
    command = [sys.executable, "-X", "faulthandler", str(ROOT / "runner.py"), job["layout"], job["arm"],
               "--freeze", str(FREEZE), "--out", str(out)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    launch = job | {"pid": None, "started_unix_s": current, "command": command, "freeze_sha256": frozen_hash}
    with (directory / "worker.log").open("x") as stream:
        try:
            worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        except OSError as error:
            stream.write(f"Could not start native process: {error}\n")
            stream.flush()
            write(directory / "launch.json", launch)
            return close_attempt(directory, launch, INFRASTRUCTURE_MISSING_CODE, frozen,
                                 time.time() >= cutoff)
        launch["pid"] = worker.pid
        write(directory / "launch.json", launch)
        try:
            code = worker.wait(timeout=max(0., cutoff - time.time()))
            cut = code == -signal.SIGALRM and time.time() >= cutoff
        except subprocess.TimeoutExpired:
            cut = True
            code = stop_group(worker)
        except BaseException:
            stop_group(worker)
            raise
    return close_attempt(directory, launch, code, frozen, cut)


def recover_attempt(directory, frozen):
    """Recover a finalized child receipt without starting a second live actor."""
    if (directory / "exit.json").is_file():
        return read(directory / "exit.json")
    launch_path = directory / "launch.json"
    require(launch_path.is_file(), f"Incomplete launch metadata at {directory}")
    launch = read(launch_path)
    with (directory / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        completed = (directory / "run" / "manifest.json").is_file()
        return close_attempt(directory, launch, 0 if completed else INFRASTRUCTURE_MISSING_CODE, frozen,
                             time.time() >= frozen["hard_deadline_unix_s"])


def run_job(job, frozen, digest):
    root = RUNS / job["layout"] / job["arm"]
    root.mkdir(parents=True, exist_ok=True)
    existing = sorted(root.glob("attempt_*"))
    last = None
    for directory in existing:
        last = recover_attempt(directory, frozen)
        require(last["freeze_sha256"] == digest and all(last[key] == job[key] for key in job),
                f"Unregistered attempt receipt: {directory}")
        if last["result_path"]:
            require(sha(last["result_path"]) == last["result_sha256"], f"Changed attempt outcome: {directory}")
        if last["status"] != "technical_failure" or last["actor_started"]:
            return last
    for index in range(len(existing) + 1, 3):
        current = attempt(job, root / f"attempt_{index:03d}", frozen, digest)
        if not current:
            break
        last = current
        if last["status"] != "technical_failure" or last["actor_started"]:
            return last
    if last:
        return last
    return job | {"status": "deadline_not_started", "exit_code": DEADLINE_MISSING_CODE,
                  "observed_exit_unix_s": time.time(), "freeze_sha256": digest, "pid": None,
                  "started_unix_s": None, "command": None, "run_path": None, "result_path": None,
                  "result_sha256": None, "worker_log_sha256": None,
                  "last_verified_paid_lower_bound": None, "preserved_checkpoints": {}, "actor_started": False}


def run(workers):
    require(1 <= workers <= 6, "Use between one and six native workers")
    frozen = read(FREEZE)
    digest = sha(FREEZE)
    require(frozen["phase"] == "formal" and frozen["protocol_sha256"] == sha(PROTOCOL)
            and frozen["hard_deadline_unix_s"] == deadline(read(PROTOCOL)),
            "The registered protocol or cutoff changed after sealing")
    for name in ("actor_files", "evaluator_files", "simulator_only_files", "validation_dependencies_sha256"):
        verify(frozen[name])
    RUNS.mkdir(parents=True, exist_ok=True)
    final = RUNS / "phase_receipt.json"
    with (RUNS / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not final.exists(), "The formal matrix already has a corresponding final receipt")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(lambda job: run_job(job, frozen, digest), frozen["jobs"]))
        status = Counter(row["status"] for row in rows)
        write(final, {"phase": "formal", "freeze_sha256": digest,
                      "hard_deadline_unix_s": frozen["hard_deadline_unix_s"],
                      "closed_unix_s": time.time(), "status_counts": dict(status), "episodes": rows})
    print(f"Recorded every registered run: {dict(status)}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("seal", "run"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if args.command == "seal":
        seal()
    else:
        run(args.workers)


if __name__ == "__main__":
    main()
