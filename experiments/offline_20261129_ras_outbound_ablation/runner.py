#!/usr/bin/env python3
"""Bind the frozen synthetic ablation to the original regional actor."""

import argparse
import faulthandler
import importlib.util
from pathlib import Path
import sys

from study import ARMS, COHORTS, ROOT, freeze_path, read, require, sha, verify


SOURCE = ROOT.parent / "region_global_revision_20261122/next/global_attribution"


def main():
    faulthandler.enable()
    interface = argparse.ArgumentParser(description=__doc__)
    interface.add_argument("layout")
    interface.add_argument("arm", choices=ARMS)
    interface.add_argument("--freeze", type=Path, required=True)
    interface.add_argument("--out", type=Path, required=True)
    args = interface.parse_args()
    frozen = read(args.freeze)
    cohort = frozen["phase"]
    require(cohort in COHORTS and args.freeze.resolve() == freeze_path(cohort)
            and frozen["protocol_sha256"] == sha(ROOT / frozen["protocol_relative"])
            and frozen["same_state_validation_sha256"] == sha(frozen["same_state_validation_path"]),
            "Only an exactly sealed native request may run")
    require(sum(job["layout"] == args.layout and job["arm"] == args.arm for job in frozen["jobs"]) == 1,
            "Unregistered layout and method")
    require(args.out.resolve().is_relative_to(ROOT / "execution" / cohort), "Attempt must be in the sealed cohort tree")
    verify(frozen["simulator_only_files"])
    from outbound_scoring import bind_actor

    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location("nso_archived_region_attribution", SOURCE / "runner.py")
    actor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor)
    actor.ROOT = ROOT
    with bind_actor(actor, args.arm, output=args.out.resolve()):
        actor.main()


if __name__ == "__main__":
    main()
