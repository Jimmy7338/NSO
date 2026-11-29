"""Isolate the temporal support of route scoring in the archived RAS actor."""

from contextlib import contextmanager
from itertools import combinations
import json
from math import isclose
from pathlib import Path

import numpy as np


ARMS = ("A", "B", "C")
CONTRASTS = tuple(combinations(ARMS, 2))
VOXEL_AREA_M2 = .15 ** 2


def route_components(state, route, native_row, attempted):
    """Estimate endpoint and route yield with the same native sensor model."""
    mapper = state["mapper"]
    area = mapper.config.resolution_m ** 2
    radar, camera = state["gain"].route_masks(mapper, route["outbound_states"][-1:], attempted)
    radar_count, camera_count = int(radar.sum()), int(camera.sum())
    posterior = native_row["gain_posterior"]
    endpoint = area * (radar_count * posterior["radar"] + camera_count * posterior["camera"])
    coverage = native_row["coverage_only_proxy"]
    quality = native_row["quality_total_proxy"]
    if not isclose(coverage + quality, native_row["common_total_proxy"], abs_tol=1e-10, rel_tol=1e-12):
        raise ValueError("Archived coverage and measured-surface terms do not sum to the complete score")
    # The full estimator replaces the historical clipped endpoint. No further
    # explicit reward clipping applies to the endpoint or to the route.
    return {"endpoint_radar_cells": radar_count, "endpoint_camera_cells": camera_count,
            "outbound_radar_cells": native_row["predicted_radar_cells"],
            "outbound_camera_cells": native_row["predicted_camera_cells"],
            "posterior": posterior, "area_per_cell_m2": area, "endpoint_gain_m2": endpoint,
            "outbound_gain_m2": coverage, "surface_reobservation_proxy_m2": quality,
            "gain_m2_by_arm": {"A": endpoint, "B": coverage, "C": coverage + quality}}


def native_rank(routes, values):
    order = sorted(routes, key=lambda route: (-values[route["candidate_id"]], route["cost"], route["candidate_id"]))
    ids = [route["candidate_id"] for route in order]
    return ids, ids[0] if ids and values[ids[0]] > 0 else None


def capture_predicted_surfaces(path, mapper, candidates):
    """Archive the native quality gain support and its strongest route viewpoint."""
    from env.grid_exploration import GridConfig
    from nso.camera_joint_planner_v2 import CameraJointPlannerV2
    from utils.reconstruction_metrics import ray_scene

    config = mapper.config
    grid = GridConfig(resolution_m=config.resolution_m, robot_radius_m=config.robot_radius_m,
                      sensor_range_m=config.max_depth_m, sensor_fov_deg=360, max_steps=config.max_steps)
    planner = CameraJointPlannerV2(grid, config, semantic=False, route=False,
                                  quality_weight=1., semantic_weight=0.)
    planner.set_mapping(mapper)
    planner.quality = mapper.quality_evidence()
    mesh = mapper.mesh()
    planner.ray = ray_scene(mesh) if len(mesh.triangles) else None
    points = np.empty((0, 3)) if planner.quality is None else planner.quality["point"]
    poses = sorted({tuple(pose) for row in candidates for pose in row["outbound_states"][1:]})
    indices = {pose: index for index, pose in enumerate(poses)}
    gains = [planner._quality_gain(pose[:2], pose[2])[0] for pose in poses]
    candidate_indices, indptr, point_indices, pose_indices, contributions = [], [0], [], [], []
    for candidate in candidates:
        route = [indices[tuple(pose)] for pose in candidate["outbound_states"][1:]]
        matrix = np.asarray([gains[index] for index in route])
        maximum = matrix.max(axis=0)
        positive = np.flatnonzero(maximum > 0)
        best = matrix.argmax(axis=0)[positive]
        m2 = maximum[positive] * VOXEL_AREA_M2
        if not isclose(float(m2.sum()), candidate["surface_reobservation_proxy_m2"], rel_tol=1e-11, abs_tol=1e-10):
            raise ValueError("Replaying native predicted surface support changed the measured-surface proxy")
        candidate_indices.append(candidate["candidate_id"])
        point_indices.extend(positive.tolist())
        pose_indices.extend(np.asarray(route)[best].tolist())
        contributions.extend(m2.tolist())
        indptr.append(len(point_indices))
    np.savez_compressed(path, points_xyz_m=np.asarray(points), poses_rc_heading=np.asarray(poses, dtype=np.int32),
                        candidate_ids=np.asarray(candidate_indices, dtype=np.int32),
                        candidate_indptr=np.asarray(indptr, dtype=np.int64),
                        point_index=np.asarray(point_indices, dtype=np.int32),
                        strongest_view_pose_index=np.asarray(pose_indices, dtype=np.int32),
                        contribution_m2=np.asarray(contributions))


class PrefixCaptured(RuntimeError):
    """The independently checked development prefix reached its requested control."""


class TripletRecorder:
    def __init__(self, arm, output, stop_at=None):
        self.arm, self.output, self.stop_at = arm, Path(output), stop_at
        self.context = None
        self.diverged = set()
        self.native_choices = None

    def install(self, original_install, components, runtime, planner):
        self.backend = components._cpu_backend
        # The archived actor's wrapper can supply a cached admitted-candidate
        # batch. Invoke it once, then change only the active scoring column.
        original_native_scores = self.backend._scores_v10_1

        def native_scores(state, routes, attempted):
            scores, raw = original_native_scores(state, routes, attempted)
            context = self.context
            mode = self.backend.args.cpu_score_mode
            if context is None:
                return scores, raw
            adjusted = {candidate: [] for candidate in ARMS}
            for route, native_row, complete_value in zip(routes, raw, scores[mode], strict=True):
                if route["candidate_id"] != native_row["candidate_id"]:
                    raise ValueError("Native route and score ordering changed")
                terms = route_components(state, route, native_row, attempted)
                raw_gain = terms["gain_m2_by_arm"]
                # C retains the exact original operation order and rounding.
                coverage_only = complete_value - terms["surface_reobservation_proxy_m2"]
                candidate_scores = {"A": coverage_only + (raw_gain["A"] - raw_gain["B"]),
                                    "B": coverage_only,
                                    "C": complete_value}
                context["candidate_by_id"][route["candidate_id"]] = dict(
                    candidate_id=route["candidate_id"], pose=route["pose"],
                    outbound_states=route["outbound_states"], outbound_actions=route["outbound_actions"],
                    return_states=route["return_states"], return_actions=route["return_actions"],
                    outbound_cost=route["outbound_cost"], return_cost=route["return_cost"],
                    roundtrip_cost=route["cost"], native_active_score_by_arm=candidate_scores, **terms)
                for candidate in ARMS:
                    adjusted[candidate].append(candidate_scores[candidate])
            if context["native_pool"] is None:
                context["native_pool"] = routes
            return (scores if self.arm == "C" else {**scores, mode: adjusted[self.arm]}), raw

        self.backend._scores_v10_1 = native_scores
        installed = original_install(components, runtime, planner)
        select = self.backend.select_target
        (self.output / "outbound_triplet.jsonl").touch(exist_ok=False)
        self.native_choices = installed[0]

        def record_selection(scene_index):
            self.context = {"candidate_by_id": {}, "native_pool": None, "regional": None}
            try:
                chosen = select(scene_index)
                self.record(scene_index)
            finally:
                self.context = None
            return chosen

        self.backend.select_target = record_selection
        return installed

    def rerank(self, original, planner, audit, routes, native_rows, resolution, target, outbound):
        selected, c_ranking = original(planner, audit, routes, native_rows, resolution, target, outbound)
        if not (target and outbound and self.context is not None):
            raise ValueError("All three arms require the same archived door attribution and full regional estimator")
        context = self.context
        state = self.backend.scenes[0]
        attempted = state["gain"].attempted_camera_mask(state["mapper"], state["ledger"].planning_camera_poses())
        route_by_pose = {tuple(route["pose"]): route for route in routes}
        native_by_id = {row["candidate_id"]: row for row in native_rows}
        regional_candidates = []
        for c_row in c_ranking:
            route = route_by_pose[tuple(c_row["pose"])]
            identifier = route["candidate_id"]
            original_score = c_row["original_score_m2"]
            attribution = c_row["attribution_delta_m2"]
            clipped = c_row["endpoint_visibility_capped_m2"]
            # Original-score and attribution fields preserve all shared terms.
            # Substitute only the reward added by the archived rerank.
            native_row = native_by_id[identifier]
            existing = context["candidate_by_id"].get(identifier)
            components = existing or route_components(state, route, native_row, attempted)
            gain = components["gain_m2_by_arm"]
            scores = {arm: original_score + attribution + (gain[arm] - clipped) for arm in ARMS}
            if scores["C"] != c_row["score_m2"]:
                raise ValueError("The unified formula changed the published C score")
            regional_candidates.append((identifier, route, c_row, scores))

        def order(candidate, arm):
            _, route, row, scores = candidate
            return -scores[arm], route["cost"], tuple(row["pose"])

        rankings = {arm: sorted(regional_candidates, key=lambda candidate: order(candidate, arm)) for arm in ARMS}
        context["regional"] = rankings
        if self.arm == "C":
            return selected, c_ranking
        ranked = rankings[self.arm]
        return ranked[0][1], [row | {"score_m2": scores[self.arm]} for _, _, row, scores in ranked]

    def record(self, scene_index):
        from nso.cpu_sensor_contract_v10 import json_value
        import hashlib

        context = self.context
        state = self.backend.scenes[scene_index]
        packet = state["packet"]
        call = self.backend.calls[-1]
        native_choice = self.native_choices[-1]
        selected = state["selected"]
        active_id = None if selected is None else selected["candidate_id"]
        candidates = context["candidate_by_id"]
        native_pool = context["native_pool"] or []
        native = {arm: native_rank(native_pool, {key: value["native_active_score_by_arm"][arm]
                                                for key, value in candidates.items()})
                  for arm in ARMS}
        regional = context["regional"]
        if regional is None:
            order = {arm: native[arm][0] for arm in ARMS}
            top = {arm: native[arm][1] for arm in ARMS}
        else:
            order = {arm: [candidate[0] for candidate in rows] for arm, rows in regional.items()}
            top = {arm: ids[0] for arm, ids in order.items()}
            for identifier, _, original, scores in regional["C"]:
                candidates[identifier].update(
                    regional_score_by_arm=scores, standing_region_id=original["standing_region_id"],
                    credited_region_id=original["credited_region_id"], entrance_id=original["entrance_id"],
                    archived_endpoint_clip_m2=original["endpoint_visibility_capped_m2"],
                    archived_regional_score_m2=original["original_score_m2"],
                    attribution_delta_m2=original["attribution_delta_m2"])
        if top[self.arm] != active_id:
            raise ValueError("The actual selection disagrees with the scored triplet arm")
        call_id, paid = call["call_id"], packet.action_id
        belief = np.ascontiguousarray(state["mapper"].belief)
        fresh = {contrast for contrast in CONTRASTS if top[contrast[0]] != top[contrast[1]]} - self.diverged
        candidate_rows = [candidates[index] for index in sorted(candidates)]
        file = None
        if fresh:
            file = f"surface_prediction_call_{call_id:04d}.npz"
            capture_predicted_surfaces(self.output / file, state["mapper"], candidate_rows)
            np.savez_compressed(self.output / f"shared_state_call_{call_id:04d}.npz", belief=belief)
        self.diverged.update(fresh)
        row = {
            "active_arm": self.arm, "selection_call_id": call_id, "paid_before": paid,
            "start_pose": [*packet.position, packet.heading], "remaining_paid": state["ledger"].remaining_budget,
            "packet_sha256": packet.sha256(), "observed_belief_sha256": hashlib.sha256(belief.tobytes()).hexdigest(),
            "decision_origin": native_choice["decision_origin"], "native_score_mode": self.backend.args.cpu_score_mode,
            "actual_candidate_id": active_id, "chosen_candidate_id_by_arm": top,
            "ranking_candidate_ids_by_arm": order, "candidate_rows": candidate_rows,
            "eligible_regional_count": 0 if regional is None else len(regional["C"]),
            "first_disagreement_contrasts": ["".join(c) for c in sorted(fresh)],
            "surface_prediction_file": file,
        }
        with (self.output / "outbound_triplet.jsonl").open("a") as stream:
            stream.write(json.dumps(json_value(row), allow_nan=False, separators=(",", ":")) + "\n")
        if self.stop_at is not None and self.stop_at(row):
            report = {"native_selection": call["outputs"], "regional_selection": native_choice, "intersection": row}
            (self.output / "development_prefix_capture.json").write_text(json.dumps(json_value(report), allow_nan=False))
            raise PrefixCaptured(f"Captured shared saved-state probe at {paid}")


@contextmanager
def bind_actor(actor, arm, output, *, stop_at=None):
    """Attach only a scoring switch and sensor-only diagnostic receipts."""
    import regional_adapter

    if arm not in ARMS:
        raise ValueError(f"Unknown outbound scoring arm {arm}")
    recorder = TripletRecorder(arm, output, stop_at)
    inherited_install, inherited_rerank = regional_adapter.install, actor.rerank
    regional_adapter.install = lambda *args: recorder.install(inherited_install, *args)
    actor.rerank = lambda *args, **kwargs: recorder.rerank(inherited_rerank, *args, **kwargs)
    try:
        yield
    finally:
        regional_adapter.install, actor.rerank = inherited_install, inherited_rerank
