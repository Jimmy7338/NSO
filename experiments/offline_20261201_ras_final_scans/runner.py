#!/usr/bin/env python3
"""Bind a sealed A/B/C request to the archived regional closed-loop actor."""

import argparse
from contextlib import ExitStack
import faulthandler
import fcntl
import importlib.util
from pathlib import Path
import signal
import sys
import time

from study import ARMS, FREEZE, ROOT, RUNS, read, require, sha, verify

SOURCE = ROOT.parent / "region_global_revision_20261122" / "next" / "global_attribution"


def run_actor(args, frozen):
    from final_scoring import bind_actor

    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location("frozen_ras_scanned_actor", SOURCE / "runner.py")
    actor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor)
    actor.ROOT = ROOT
    with ExitStack() as stack:
        stack.enter_context(bind_actor(actor, args.arm, output=args.out))
        if frozen["execution"] == "development_validated_adapter":
            from common_execution import bind_execution
            stack.enter_context(bind_execution(actor, output=args.out))
        actor.main()


def main():
    faulthandler.enable()
    interface = argparse.ArgumentParser(description=__doc__)
    interface.add_argument("layout")
    interface.add_argument("arm", choices=ARMS)
    interface.add_argument("--freeze", type=Path, required=True)
    interface.add_argument("--out", type=Path, required=True)
    args = interface.parse_args()
    args.out = args.out.resolve()
    frozen = read(args.freeze)
    require(frozen["phase"] == "formal" and args.freeze.resolve() == FREEZE
            and frozen["protocol_sha256"] == sha(ROOT / frozen["protocol_relative"])
            and frozen["same_state_validation_sha256"] == sha(frozen["same_state_validation_path"])
            and frozen["collision_validation_sha256"] == sha(frozen["collision_validation_path"]),
            "Only a sealed, validated A/B/C run may start")
    matching = [job for job in frozen["jobs"] if job["layout"] == args.layout and job["arm"] == args.arm]
    require(len(matching) == 1 and args.out.name == "run" and args.out.parent.name.startswith("attempt_")
            and args.out.parent.parent == RUNS / args.layout / args.arm,
            "Unregistered layout, arm or attempt path")
    with (args.out.parent / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remaining = frozen["hard_deadline_unix_s"] - time.time()
        require(remaining > 0, "No native activity is permitted after the registered deadline")
        # Applies even if the supervising shell is lost while this actor runs.
        signal.setitimer(signal.ITIMER_REAL, remaining)
        verify(frozen["actor_files"])
        verify(frozen["simulator_only_files"])
        run_actor(args, frozen)


if __name__ == "__main__":
    main()
