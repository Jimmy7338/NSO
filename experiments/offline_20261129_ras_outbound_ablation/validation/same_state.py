"""Qualify the three arms on archived online observations before formal execution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "region_independent_floors_20261123"
SOURCE = ROOT.parent / "region_global_revision_20261122/next/global_attribution"
PREVIOUS = BASE / "FORMAL_FREEZE.json"
PUBLISHED = BASE / "execution/formal/phase_receipt.json"
OUTPUT = ROOT / "validation/SAME_STATE.json"
SCORE = ROOT / "outbound_scoring.py"
CAPTURE = "development_prefix_capture.json"
LAYOUTS = ("ind26_vertical_spine", "ind26_bent_corridor", "ind26_offset_ring", "ind26_double_loop")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def worker(layout, paid, work):
    sys.path[:0] = [str(ROOT), str(SOURCE)]
    from outbound_scoring import bind_actor, PrefixCaptured

    work.mkdir()
    freeze = read(PREVIOUS)
    freeze["jobs"] = [row | {"arm": "C"} for row in freeze["jobs"] if row["arm"] == "combined_S"]
    protocol = BASE / freeze["protocol_relative"]
    (work / protocol.name).write_bytes(protocol.read_bytes())
    frozen = work / "QUALIFICATION_FREEZE.json"
    write(frozen, freeze)
    spec = importlib.util.spec_from_file_location("qualification_published_actor", SOURCE / "runner.py")
    actor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor)
    actor.ROOT = work
    out = work / "run"
    sys.argv = [str(SOURCE / "runner.py"), layout, "C", "--freeze", str(frozen), "--out", str(out)]
    try:
        with bind_actor(actor, "C", output=out, stop_at=lambda row: row["paid_before"] == paid):
            actor.main()
    except PrefixCaptured:
        print(f"Captured {layout} at paid {paid}", flush=True)
        return
    raise ValueError("The independent archived-state probe did not execute")


def check(layout, paid, work, archive):
    old = Path(archive["run_path"])
    manifest = read(old / "manifest.json")
    assert sha(old / "manifest.json") == archive["result_sha256"]
    for source in ("regional_choices.json", "global_choices.json", "steps.json",
                   "observed_belief_trace.npz", "initial_raw_rgbd_scan_sha256.json"):
        assert sha(old / source) == manifest["files_sha256"][source]
    capture = work / "run" / CAPTURE
    development = read(capture)
    intersection = development["intersection"]
    call_id = intersection["selection_call_id"]
    archived_native, = [row for row in read(old / "global_choices.json") if row["call_id"] == call_id]
    archived_region, = [row for row in read(old / "regional_choices.json") if row["selection_call_id"] == call_id]
    if development["native_selection"] != archived_native["outputs"]:
        data = development["native_selection"]
        old_output = archived_native["outputs"]
        raise ValueError(f"C native output drift for {layout} at {paid}: "
                         f"{[k for k in old_output if old_output[k]!=data.get(k)]}")
    assert development["regional_selection"] == archived_region, (layout, paid, "C regional output drift")
    assert archived_region["paid_before"] == intersection["paid_before"] == paid
    assert intersection["remaining_paid"] == archived_native["inputs"]["remaining_budget"] == 192-paid
    assert intersection["start_pose"] == archived_region["start_pose"]
    original_packet = read(old / ("initial_raw_rgbd_scan_sha256.json" if not paid else "steps.json"))
    original_packet = original_packet[paid-1] if paid else original_packet
    assert intersection["packet_sha256"] == original_packet["packet_sha256"]
    import numpy as np
    with np.load(old / "observed_belief_trace.npz", allow_pickle=False) as belief:
        original_belief = belief["belief"][paid]
    assert intersection["observed_belief_sha256"] == hashlib.sha256(np.ascontiguousarray(original_belief).tobytes()).hexdigest()
    native_routes = {r["candidate_id"]: r for r in archived_native["outputs"]["candidates"]}
    native_terms = {r["candidate_id"]: r for r in archived_native["outputs"]["score_audit"]}
    candidates = intersection["candidate_rows"]
    assert {r["candidate_id"] for r in candidates} == set(native_routes)
    for r in candidates:
        i = r["candidate_id"]
        route = native_routes[i]
        assert all(r[key] == route[key] for key in ("pose", "outbound_states", "outbound_actions",
                                                   "return_states", "return_actions", "outbound_cost", "return_cost"))
        assert r["roundtrip_cost"] == route["cost"]
        term = native_terms[i]
        a, b, c = (r["gain_m2_by_arm"][k] for k in "ABC")
        area, post = r["area_per_cell_m2"], term["gain_posterior"]
        assert r["posterior"] == post
        assert isclose(a, area*(r["endpoint_radar_cells"]*post["radar"]+r["endpoint_camera_cells"]*post["camera"]),
                       abs_tol=1e-10)
        assert isclose(b, area*(r["outbound_radar_cells"]*post["radar"]+r["outbound_camera_cells"]*post["camera"]),
                       abs_tol=1e-10)
        assert r["outbound_radar_cells"] >= r["endpoint_radar_cells"]
        assert r["outbound_camera_cells"] >= r["endpoint_camera_cells"]
        assert isclose(c, term["common_total_proxy"], abs_tol=1e-10)
        assert isclose(c-b, term["quality_total_proxy"], abs_tol=1e-10)
        if "regional_score_by_arm" in r:
            v = r["regional_score_by_arm"]
            assert isclose(v["C"]-v["B"], term["quality_total_proxy"], abs_tol=1e-10)
            assert isclose(v["B"]-v["A"], b-a, abs_tol=1e-10)
        else:
            v = r["native_active_score_by_arm"]
            assert isclose(v["C"]-v["B"], term["quality_total_proxy"], abs_tol=1e-10)
            assert isclose(v["B"]-v["A"], b-a, abs_tol=1e-10)
    old_selection = archived_native["outputs"]["selected"]
    assert intersection["chosen_candidate_id_by_arm"]["C"] == (old_selection and old_selection["candidate_id"])
    return {
        "layout":layout, "paid":paid, "decision_origin":archived_region["decision_origin"], "candidate_count":len(candidates),
        "eligible_regional_count":intersection["eligible_regional_count"],
        "exact_archived_C_native_and_regional_selection":True, "same_packet_and_belief":True,
        "exact_common_candidates_routes_and_costs":True, "prior_same_across_arm_scores":True,
        "archive_manifest_sha256":sha(old / "manifest.json"), "archived_native_output_sha256":archived_native["output_sha256"],
        "capture_sha256":sha(capture), "intersection":intersection,
    }


def main():
    if len(sys.argv) > 1:
        worker(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
        return
    probes = [(layout, 0) for layout in LAYOUTS] + [("ind26_offset_ring", 115)]
    archives = {row["layout"]:row for row in read(PUBLISHED)["episodes"] if row["arm"] == "combined_S"}
    thread_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PYTHONDONTWRITEBYTECODE="1")
    captures = ROOT / "validation/saved_state_captures"
    captures.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="ras-outbound-prefix-", dir=ROOT/"validation") as temp:
        def run(probe):
            layout, paid = probe
            temp_dir = Path(temp) / f"{layout}_{paid}"
            subprocess.run([sys.executable, str(Path(__file__)), layout, str(paid), str(temp_dir)],
                           env=thread_env, check=True, cwd=ROOT)
            row = check(layout, paid, temp_dir, archives[layout])
            import shutil
            source = temp_dir / "run"
            copied = []
            for file in (*source.glob("surface_prediction_call_*.npz"), *source.glob("shared_state_call_*.npz")):
                if file.name.endswith(f"{row['intersection']['selection_call_id']:04d}.npz"):
                    target = captures / f"{layout}_{paid}_{file.name}"
                    shutil.copyfile(file, target)
                    copied.append({"path": str(target.relative_to(ROOT)), "sha256":sha(target)})
            row["archived_surface_prediction_arrays"] = copied
            return row
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(run, probes))
    write(OUTPUT, {"schema":"nso.ras.outbound.ablation.same_state.v1", "status":"pass",
                   "source_freeze_sha256":sha(PREVIOUS), "phase_receipt_sha256":sha(PUBLISHED),
                   "policy_sha256":sha(SCORE), "verifier_sha256":sha(Path(__file__)),
                   "archive_global_runner_sha256":sha(SOURCE / "runner.py"),
                   "archive_complete_scoring_sha256":sha(SOURCE / "score.py"),
                   "shared_upper_limit":"No explicit upper clip in the published complete outbound gain",
                   "origin":"Black-box C actor replay of an archived online prefix, simultaneous A/B/C same-input scoring",
                   "cases":results})
    print(f"Qualified {len(results)} archived online states", flush=True)


if __name__ == "__main__":
    main()
