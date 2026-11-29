"""Stage the inherited V2 exact-sweep support cache for each pre-registered floor."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil

import numpy as np

from preflight import NEIGHBORS, grid_coords
from scene import ANALYSES, HERE, SPECS, sha, source_scene


CONTINUITY = ANALYSES / "external_support_continuity_20261126"
SOURCE = CONTINUITY / "repair_geometry.py"


def prepare(floor):
    registered = [start for start in SPECS.values() if start["source_floor"] == floor]
    if len(registered) != 2:
        raise ValueError("The formal floor must have precisely two registered starts")
    original = HERE / f"admission_cache/{floor}.npz"
    out = HERE / f"precomputed_assets/{floor}.npz"
    shape = tuple(registered[0]["shape"])
    inherited = CONTINUITY / f"scenes/precomputed_assets/{floor}.npz"
    with np.load(original, allow_pickle=False) as archive:
        old = {key: archive[key] for key in archive.files}
    if inherited.is_file():
        shutil.copyfile(inherited,out)
        with np.load(out,allow_pickle=False) as archive:
            actual = {key: archive[key] for key in archive.files}
        inherited_hash = sha(inherited)
    else:
        spec=spec_from_file_location("v2_motion_geometry_for_new_sources",SOURCE)
        native=module_from_spec(spec)
        spec.loader.exec_module(native)
        geometry=native.RepairedMotionGeometry(source_scene(floor),np.asarray(registered[0]["world_from_source"]))
        actual={key:value.copy() for key,value in old.items()}
        occ,valid,edges=actual["occupancy"],actual["robot_valid"],actual["edge_valid"]
        for cell in np.ndindex(shape):
            if not valid[cell] and geometry.valid(grid_coords(shape,cell),radius=.20):
                valid[cell]=True
                occ[cell]=False
        for r,c in np.argwhere(valid):
            for h in (1,2):
                dr,dc=NEIGHBORS[h]
                target=int(r+dr),int(c+dc)
                if (target[0]<shape[0] and target[1]<shape[1] and valid[target]
                        and not edges[r,c,h] and geometry.valid(grid_coords(shape,(r,c)),grid_coords(shape,target),.20)):
                    edges[r,c,h]=edges[*target,(h+2)%4]=True
        with out.open("xb") as stream:
            np.savez_compressed(stream,**actual)
        inherited_hash=None
    if (np.any(old["robot_valid"] & ~actual["robot_valid"]) or np.any(old["edge_valid"] & ~actual["edge_valid"])
            or not np.array_equal(actual["room_labels"],old["room_labels"])):
        raise ValueError("Formal cache diverged from the add-only support interpretation")
    receipt={"floor":floor,"strict_admission_cache_sha256":sha(original),"formal_swept_cache_sha256":sha(out),
             "carry_forward_v2_cache_sha256":inherited_hash,"shared_v2_motion_source_sha256":sha(SOURCE),
             "old_valid_centers":int(old["robot_valid"].sum()),"new_valid_centers":int(actual["robot_valid"].sum()),
             "old_swept_directed_edges":int(old["edge_valid"].sum()),"new_swept_directed_edges":int(actual["edge_valid"].sum()),
             "actor_calls":0}
    target=HERE/"motion_receipts"
    target.mkdir(exist_ok=True)
    (target/f"{floor}.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(f"Prepared fixed formal sweep cache: {floor}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("floor")
    prepare(parser.parse_args().floor)
