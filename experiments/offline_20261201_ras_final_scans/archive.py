#!/usr/bin/env python3
"""Index the final evidence and stage shareable files without redistributing scans."""

import hashlib
import json
from pathlib import Path
import shutil

from study import ROOT, read, sha


STAGING = ROOT / "publication" / "payload"
RUNS = ROOT / "execution" / "formal"
RESULTS = ROOT / "results" / "formal"
PUBLIC_TOP = ("PROTOCOL.json", "FORMAL_FREEZE.json", "TSDF_BASELINE.md", "final_scoring.py",
              "tsdf_gain.py", "runner.py", "study.py", "evaluate.py", "archive.py", "README.md",
              "REMOTE_PREREGISTRATION.json")
PUBLIC_VALIDATION = ("COLLISIONS.json", "COLLISION_DIAGNOSIS.json", "ARCHIVED_TRAVERSED_CONTROLS.json",
                     "SAME_STATE.json", "scanned_smoke_receipt.json", "same_state.py", "scanned_smoke.py",
                     "collisions.py", "archived_controls.py")
PUBLIC_SCENES = ("SCENE_SOURCE_ORDER.json", "FORMAL_SCENE_MANIFEST.json", "STARTS.json",
                 "actor_freeze_holdout.json", "evaluator_freeze_holdout.json", "reference_protocol.json",
                 "INHERITED_ADMISSION.json", "RESERVE_ADMISSION.json", "V2_ACTUAL_RESERVE.json", "REPLICA_TWO_LEVELS.json")


def record_optional(path):
    if path.is_file():
        return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
    return None


def choose_artifacts():
    paths = [ROOT / name for name in PUBLIC_TOP]
    paths += [ROOT / "validation" / name for name in PUBLIC_VALIDATION]
    scenes = ROOT / "holdout_scenes"
    paths += [scenes / name for name in PUBLIC_SCENES]
    paths += list(scenes.glob("*.py"))
    paths += list(scenes.glob("source_preflights/*.json"))
    for directory in ("compact_preflights", "cold_preflights", "compact_cold_preflights",
                      "v2_cold_preflights", "v2_preflights", "motion_receipts"):
        paths += list(scenes.glob(f"{directory}/*.json"))
    paths += list(scenes.glob("assets/*.receipt.json"))
    paths += list(scenes.glob("assets/*/ACQUISITION_COMPLETE.json"))
    paths += list(scenes.glob("assets/*/PREDECLARED_CANDIDATE.json"))
    paths += list(scenes.glob("assets/*/PREDECLARED_ORDER.json"))
    paths += list(scenes.glob("assets/replica_source/*.receipt.json"))
    paths += list((ROOT / "validation" / "exact_geometry").glob("*.json"))
    paths += list(RESULTS.glob("*.csv")) + list(RESULTS.glob("*.md")) + list(RESULTS.glob("*.json"))
    paths += [RUNS / "phase_receipt.json"]
    return [p for p in paths if p.is_file()]


def native_index():
    outputs = []
    for attempt in sorted(RUNS.glob("*/*/attempt_*")):
        native = attempt / "run"
        launch = read(attempt / "launch.json") if (attempt / "launch.json").is_file() else {}
        exit_data = read(attempt / "exit.json") if (attempt / "exit.json").is_file() else {}
        files = (native / key for key in (
            "manifest.json", "steps.json", "failure.json", "heartbeat.json", "checkpoint_summary.json",
            "runtime_summary.json", "global_choices.json", "regional_choices.json", "local_choices.json",
            "scoring_triplet.jsonl", "observed_belief_trace.npz", "initial_raw_rgbd_scan_sha256.json"))
        outputs.append({"layout": launch.get("layout"), "arm": launch.get("arm"),
                        "status": exit_data.get("status"), "attempt": str(attempt),
                        "records": [item for item in
                                    map(record_optional, (attempt / "launch.json", attempt / "exit.json",
                                                         attempt / "worker.log", *files,
                                                         *sorted(native.glob("*/checkpoint.json"))))
                                    if item is not None]})
    return outputs


def main():
    STAGING.mkdir(parents=True, exist_ok=False)
    protocol = read(ROOT / "PROTOCOL.json")
    formal = record_optional(RUNS / "phase_receipt.json")
    summary = record_optional(RESULTS / "summary.json")
    if formal is None and not (ROOT / "README.md").is_file():
        raise ValueError("A study ending without a formal receipt needs a documented closeout")
    if formal is not None and summary is None:
        raise ValueError("Produce the fixed-clock evaluator receipt before staging the formal results")
    for source in choose_artifacts():
        destination = STAGING / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    index = {
        "study": protocol["schema"],
        "hard_deadline_asia_shanghai": protocol["hard_deadline_asia_shanghai"],
        "formal_receipt": formal,
        "evaluator_summary": summary,
        "local_native_attempts": native_index(),
        "registered_scene_manifest": record_optional(ROOT / "holdout_scenes" / "FORMAL_SCENE_MANIFEST.json"),
        "shared_files_sha256": {
            path.relative_to(STAGING).as_posix(): sha(path)
            for path in sorted(STAGING.rglob("*")) if path.is_file()
        },
    }
    encoded = json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    (STAGING / "ARCHIVE_INDEX.json").write_bytes(encoded)
    print(f"Archive index SHA256 {hashlib.sha256(encoded).hexdigest()}")
    print(f"Local evidence {ROOT}. Staged files {STAGING}")


if __name__ == "__main__":
    main()
