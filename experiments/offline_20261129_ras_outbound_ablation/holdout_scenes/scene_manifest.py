"""Write the compact actor-free source-use, start and mask provenance manifest."""

import json
from pathlib import Path

import numpy as np

from scene import HERE, sha
from sources import ADMISSION, SOURCES


def read(path):
    return json.loads(path.read_text())


def artifact(path):
    return {"path":str(path.relative_to(HERE)),"sha256":sha(path)}


def main():
    registration=HERE/"STARTS.json"
    registered=read(registration)
    actor=HERE/"actor_freeze_holdout.json"
    evaluator=HERE/"evaluator_freeze_holdout.json"
    a,e=read(actor),read(evaluator)
    assert a["layouts"]==e["layouts"] and a["budget"]==e["budget"]==192
    assert a["actors_run"]==e["actors_run"]==a["policy_calls"]==e["policy_calls"]==0
    floors=[]
    for floor in registered["admitted_test_floors"]:
        record=HERE/f"source_preflights/{floor}.json"
        motion=HERE/f"motion_receipts/{floor}.json"
        preflight=read(record)
        details={k:v for k,v in SOURCES[floor].items() if k!="path"}
        assets=SOURCES[floor]["path"]
        starts=[name for name,s in registered["layouts"].items() if s["source_floor"]==floor]
        masks={}
        by_start=[]
        for start in starts:
            ready=HERE/"prepared"/start
            reference=HERE/"evaluator_references"/start
            initial=read(ready/"initial_state.json")
            assert initial["paid_actions"]==0 and initial["policy_select_calls"]==0
            with np.load(reference/"evaluator_truth.npz",allow_pickle=False) as arrays:
                mask=arrays["reachable"]
                masks[start]=mask
            by_start.append({"layout":start,"anchor":initial["anchor"],"seed":initial["seed"],"reachable_centres":int(mask.sum()),
                             "initial_packet_sha256":initial["initial_packet_sha256"],"initial_owner_sha256":initial["initial_owner_sha256"],
                             "initial_packet_files":[artifact(ready/"initial_frame.npz"),artifact(ready/"initial_scan.npz")],
                             "initial_unknown_reachable_cells":read(reference/"cold_start_preflight.json")["initial_unknown_reachable_cells"],
                             "evaluator_mask":artifact(reference/"evaluator_truth.npz"),
                             "reference_points":artifact(reference/"fixed_reference.npz"),
                             "scene_role":initial["scene_role"]})
        assert len(masks)==2 and np.array_equal(*masks.values())
        floors.append({"id":floor,"admitted_source_bytes_sha256":sha(assets),"prior_source_role":details["prior_source_role"],
                       "asset_source_url":details["source_url"],"source_revision":details["revision"],
                       "license":details["license"],"source_axis":details["source_axis"],
                       "fresh_independent_floor":not preflight.get("fallback",False),
                       "strict_admission":artifact(record),"fixed_formal_motion":artifact(motion),
                       "strict_room_cores":preflight["room_core_sizes"],"start_swept_separation_m":preflight["graph_start_separation_m"],
                       "common_evaluator_mask_within_floor":True,"starts":by_start})
    package={"schema":"nso.ras_outbound_ablation_fixed_scene_manifest_v1",
             "admission_actor_calls":0,"paid_actions_during_scene_selection":0,"budget_paid_actions":192,
             "registered_distinct_start_count":4,"unseen_native_scan_count":registered["holdout_floor_count"],
             "independent_unit":"The two distinct scanned floors are floor-level units. Starts from the same floor are dependent.",
             "selection_scope":"Prerecorded source provenance + original geometry/cold-sensor admission only, no policy outputs consulted.",
             "candidates":registered["verdicts"],"floors":floors,
             "frozen_inputs":{"preregistration":artifact(registration),"actor_freeze":artifact(actor),"evaluator_freeze":artifact(evaluator)}}
    with (HERE/"FORMAL_SCENE_MANIFEST.json").open("x") as stream:
        json.dump(package,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
