"""Package immutable prospective inputs and the paired native evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = "experiments/offline_20261129_ras_outbound_ablation"
COHORTS = ("original", "holdout")
NATIVE = {"audit.json", "manifest.json", "failure.json", "steps.json", "regional_choices.json",
          "regional_guards.json", "global_choices.json", "local_choices.json", "checkpoint.json",
          "runtime_summary.json", "initial_raw_rgbd_scan_sha256.json", "launch.json", "exit.json",
          "worker.log", "observed_belief_trace.npz", "outbound_triplet.jsonl"}


def read(path):
    return json.loads(Path(path).read_bytes())


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    sources = ["PROTOCOL.json", "ORIGINAL_FREEZE.json", "HOLDOUT_FREEZE.json", "study.py", "runner.py",
               "outbound_scoring.py", "validation/SAME_STATE.json", "validation/same_state.py", "publication/stage.py"]
    for path in ROOT.glob("validation/saved_state_captures/*.npz"):
        sources.append(path.relative_to(ROOT))
    for pattern in ("holdout_scenes/*.py", "holdout_scenes/*.json", "holdout_scenes/*.md",
                    "holdout_scenes/prepared/*/initial_state.json", "holdout_scenes/evaluator_references/*/RECEIPT.json"):
        sources.extend(path.relative_to(ROOT) for path in ROOT.glob(pattern))
    policy = ROOT / "outbound_scoring.py"
    sets = {cohort: read(ROOT / f"{cohort.upper()}_FREEZE.json") for cohort in COHORTS}
    for cohort, seal in sets.items():
        jobs = seal["jobs"]
        assert seal["budget"] == 192 and len(jobs) == 12
        assert len({job["layout"] for job in jobs}) == 4
        assert seal["actor_files"][str(policy)] == checksum(policy)
        assert seal["protocol_sha256"] == checksum(ROOT / "PROTOCOL.json")
        if cohort == "holdout":
            assert seal["actor_files"][str(policy)] == sets["original"]["actor_files"][str(policy)]
    return set(map(Path, sources)), sets


def result_files(seals):
    files = {Path("REVIEW_ZH.md"), Path("REVIEW_ZH.pdf"), Path("evaluate.py"), Path("figures.py"), Path("directional_witness.py"),
             Path("publication/render_review.py")}
    for pattern in ("results/figures/*.pdf", "results/figures/*.png", "results/figures/*.json", "publication/preregistration_receipt.json",
                    "validation/*IDENTITY*.json", "validation/CLOSED_LOOP*.json", "validation/EXECUTION_BINDING.json",
                    "validation/check_closed_loop.py",
                    "results/directional_depth_*.json", "results/*/*.csv", "results/*/*.json"):
        files.update(path.relative_to(ROOT) for path in ROOT.glob(pattern))
    for cohort, seal in seals.items():
        receipt_file = Path("execution") / cohort / "phase_receipt.json"
        receipt = read(ROOT / receipt_file)
        assert receipt["freeze_sha256"] == checksum(ROOT / f"{cohort.upper()}_FREEZE.json")
        assert len(receipt["episodes"]) == 12
        assert {(j["layout"], j["arm"]) for j in seal["jobs"]} == {
            (j["layout"], j["arm"]) for j in receipt["episodes"]}
        for job in receipt["episodes"]:
            if job["result_path"]:
                assert checksum(job["result_path"]) == job["result_sha256"]
        summary = read(ROOT / "results" / cohort / "summary.json")
        assert summary["provenance"]["receipt_sha256"] == checksum(ROOT / receipt_file)
        for filename, digest in summary["result_sha256"].items():
            assert checksum(ROOT / "results" / cohort / filename) == digest
        files.add(receipt_file)
    return files


def write_raw(inside, all_cohorts):
    archives = inside / "raw"
    archives.mkdir()
    for cohort in all_cohorts:
        source = ROOT / "execution" / cohort
        for tree in sorted(p for p in source.iterdir() if p.is_dir()):
            selected = sorted(p for p in tree.rglob("*") if p.is_file() and (
                p.name in NATIVE or p.name.startswith(("surface_prediction_call_", "shared_state_call_"))))
            if not selected:
                continue
            name = archives / f"{cohort}_{tree.name}.zip"
            with ZipFile(name, "x", ZIP_DEFLATED, compresslevel=6) as z:
                for file in selected:
                    z.write(file, file.relative_to(ROOT))
            with ZipFile(name) as z:
                assert z.testzip() is None
                for job in read(source / "phase_receipt.json")["episodes"]:
                    if job["layout"] != tree.name or not job["result_path"]:
                        continue
                    assert Path(job["result_path"]).relative_to(ROOT).as_posix() in z.namelist()


def stage(phase, index):
    source, freezes = inputs()
    completed = phase == "results"
    if completed:
        source |= result_files(freezes)
    destination = ROOT / "publication" / phase
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        base = Path(temporary) / phase
        payload = base / "payload"
        for rel in sorted(source):
            target = payload / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(ROOT / rel, target)
        if completed:
            write_raw(payload, COHORTS)
            if index:
                old = index.read_text()
                marker = "| 11 月 26 日 | 通用地面补测（四起点配对仿真）"
                assert old.count(marker) == 1
                row = (f"| 11 月 29 日 | 去程评分三组消融（24 轮） | [审稿结论]({DESTINATION.split('/')[-1]}/REVIEW_ZH.md)"
                       f" · [冻结协议]({DESTINATION.split('/')[-1]}/PROTOCOL.json) |\n")
                (payload / "RECENT_EXPERIMENTS.md").write_text(old.replace(marker, row + marker))
        manifest = []
        for file in sorted(path for path in payload.rglob("*") if path.is_file()):
            name = file.relative_to(payload)
            body = file.read_bytes()
            remote = "experiments/RECENT_EXPERIMENTS.md" if name.name == "RECENT_EXPERIMENTS.md" else f"{DESTINATION}/{name}"
            manifest.append({"repo_path": remote, "stage_path": str(destination/"payload"/name),
                             "git_sha1": hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest(),
                             "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)})
        (base / "upload.json").write_text(json.dumps(manifest, indent=2) + "\n")
        base.replace(destination)
    print(f"Staged {len(manifest)} entries at {destination}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preregistered", "results"))
    cli.add_argument("--index", type=Path)
    args = cli.parse_args()
    stage(args.phase, args.index)
