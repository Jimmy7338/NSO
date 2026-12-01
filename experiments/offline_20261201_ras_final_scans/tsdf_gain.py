"""Sensor-only port of the published Schmid et al. VoxelWeightEvaluator."""

from itertools import product

import numpy as np


VOXEL_M = .10
MIN_IMPACT = .01
TRUNCATION_M = .12
FRONTIER_OFFSET_VOXELS = 2
VOXEL_KEY_SCALE = 1 << 20
# Accurate-frontier order in the released implementation. The first known
# neighbor determines whether an unknown voxel is a surface frontier.
NEIGHBORS = FRONTIER_OFFSET_VOXELS * np.asarray([
    (x, y, z) for x in (1, 0, -1) for z in (0, 1, -1) for y in (0, 1, -1)
    if (x, y, z) != (0, 0, 0)
], dtype=np.int32)


def incoming_weight(distance, angular_pixel_area):
    angle = 2 * np.arctan2(VOXEL_M, 2 * distance)
    return np.square(angle / distance) / angular_pixel_area


def surface_impact(distance, old_weight, angular_pixel_area):
    new = incoming_weight(distance, angular_pixel_area)
    gain = new / (new + old_weight)
    return np.where(gain > MIN_IMPACT, gain, 0.)


def angular_pixel_area(intrinsic):
    return np.arctan(1 / intrinsic[0, 0]) * np.arctan(1 / intrinsic[1, 1])


def project(points, pose, intrinsic, shape, max_depth):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    z = local[:, 2]
    ids = np.flatnonzero((z > .15) & (z <= max_depth))
    row = np.rint(local[ids, 1] / z[ids] * intrinsic[1, 1] + intrinsic[1, 2]).astype(int)
    col = np.rint(local[ids, 0] / z[ids] * intrinsic[0, 0] + intrinsic[0, 2]).astype(int)
    valid = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    return ids[valid], row[valid], col[valid], z[ids[valid]]


def visible_voxels(scene, points, origin):
    import open3d as o3d

    delta = points - origin
    rays = np.column_stack([np.broadcast_to(origin, delta.shape), delta]).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=1)["t_hit"].numpy()
    return (1 - hit) * np.linalg.norm(delta, axis=1) <= np.sqrt(3) * VOXEL_M / 2


class TSDFGain:
    def __init__(self):
        self.frames = {}
        self.snapshot_frames = None
        self.pose_gains = {}
        self.previous_codes = np.empty(0, dtype=np.int64)
        self.previous_count = 0

    def observe(self, packet):
        frame = packet.frame
        self.frames[packet.frame_id] = (
            frame.depth_m, frame.intrinsic, frame.world_from_camera,
        )

    def refresh(self, mapper):
        from utils.reconstruction_metrics import ray_scene

        if self.snapshot_frames == mapper.frames:
            return
        if len(self.frames) != mapper.frames:
            raise ValueError("Published TSDF port must see every frame integrated by the common mapper")
        config = mapper.config
        self.snapshot_frames = mapper.frames
        self.pose_gains.clear()
        self.config, self.shape = config, mapper.shape
        depth, self.intrinsic, _ = next(iter(self.frames.values()))
        self.image_shape = depth.shape
        self.angular_area = angular_pixel_area(self.intrinsic)
        mesh = mapper.mesh()
        self.scene = ray_scene(mesh) if len(mesh.triangles) else None
        if self.scene is None:
            return

        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        # The mapper's measured zero-crossing mesh is the common TSDF surface.
        # Face centers keep large triangles from disappearing during binning.
        sampled = np.concatenate((vertices, vertices[faces].mean(axis=1)))
        surface_keys = np.unique(np.floor(sampled / VOXEL_M).astype(np.int32), axis=0)
        # Include neighbors of potential frontier cells when checking release-order
        # precedence of observed-free versus surface evidence.
        margin = 2 * FRONTIER_OFFSET_VOXELS
        two_hops = np.asarray(list(product(
            range(-margin, margin + 1, FRONTIER_OFFSET_VOXELS), repeat=3)), dtype=np.int32)
        lower = surface_keys.min(axis=0) - margin
        size = surface_keys.max(axis=0) - lower + margin + 1
        surface_ids = np.ravel_multi_index((surface_keys - lower).T, size)
        shifts = two_hops @ np.asarray([size[1] * size[2], size[2], 1], dtype=np.int64)
        offset = NEIGHBORS @ np.asarray([size[1] * size[2], size[2], 1], dtype=np.int64)
        all_ids = np.unique((surface_ids[:, None] + shifts).ravel())
        keys = np.column_stack(np.unravel_index(all_ids, size)) + lower
        points = (keys + .5) * VOXEL_M
        occupied = np.isin(all_ids, surface_ids, assume_unique=True)
        observed, weights = self.integrated_evidence(keys, points)
        frontier_ids = np.setdiff1d(np.unique((surface_ids[:, None] + offset).ravel()), surface_ids)
        frontier_index = np.searchsorted(all_ids, frontier_ids)
        frontier_index = frontier_index[~observed[frontier_index]]
        accepted = np.zeros(len(frontier_index), dtype=bool)
        undecided = np.ones(len(frontier_index), dtype=bool)
        for shift in offset:
            neighbor = np.searchsorted(all_ids, all_ids[frontier_index] + shift)
            first = undecided & (observed[neighbor] | occupied[neighbor])
            accepted[first] = occupied[neighbor[first]]
            undecided[first] = False
        frontier = np.zeros(len(all_ids), dtype=bool)
        frontier[frontier_index[accepted]] = True

        active = occupied | frontier
        self.points = points[active]
        self.occupied = occupied[active]
        self.weights = weights[active]

    def integrated_evidence(self, keys, points):
        # Current key ordering is lexicographic. Carry forward exact evidence
        # from voxels retained in the previous reconstructed support band.
        scale = VOXEL_KEY_SCALE
        if (np.abs(keys) >= scale // 2).any():
            raise ValueError("Scoring voxel coordinate exceeds the supported metric extent")
        codes = keys @ np.asarray([scale ** 2, scale, 1], dtype=np.int64)
        known = np.zeros(len(points), dtype=bool)
        weights = np.zeros(len(points))
        reused = np.zeros(len(points), dtype=bool)
        if len(self.previous_codes):
            prior = np.searchsorted(self.previous_codes, codes)
            prior = np.minimum(prior, len(self.previous_codes) - 1)
            reused = self.previous_codes[prior] == codes
            known[reused] = self.previous_known[prior[reused]]
            weights[reused] = self.previous_weights[prior[reused]]

        added_ids = np.flatnonzero(~reused)
        added_points = points[added_ids]
        frames = list(self.frames.values())
        for i, (depth, intrinsic, pose) in enumerate(frames):
            projection_points = added_points if i < self.previous_count else points
            ids, row, col, z = project(projection_points, pose, intrinsic, depth.shape, self.config.max_depth_m)
            if i < self.previous_count:
                ids = added_ids[ids]
            observed = depth[row, col]
            signed = observed - z
            valid = (observed > .15) & np.isfinite(observed)
            known[ids[valid & (signed >= -TRUNCATION_M)]] = True
            band = valid & (np.abs(signed) <= TRUNCATION_M)
            ids_band = ids[band]
            ranges = np.linalg.norm(points[ids_band] - pose[:3, 3], axis=1)
            weights[ids_band] += incoming_weight(ranges, angular_pixel_area(intrinsic))

        self.previous_codes, self.previous_count = codes, len(frames)
        self.previous_known, self.previous_weights = known, weights
        return known, weights

    def pose_gain(self, position):
        from env.virtual3d import camera_pose

        pose = camera_pose(position[:2], position[2], self.config, self.shape[0])
        ids, _, _, _ = project(self.points, pose, self.intrinsic, self.image_shape, self.config.max_depth_m)
        origin = pose[:3, 3]
        if len(ids):
            ids = ids[visible_voxels(self.scene, self.points[ids], origin)]
        gain = np.ones(len(ids))
        occupied = self.occupied[ids]
        surface = ids[occupied]
        gain[occupied] = surface_impact(
            np.linalg.norm(self.points[surface] - origin, axis=1),
            self.weights[surface],
            self.angular_area,
        )
        keep = gain > 0.
        return ids[keep], gain[keep]

    def route_gain(self, mapper, outbound_states):
        self.refresh(mapper)
        if self.scene is None:
            return 0.
        best = np.zeros(len(self.points))
        for state in dict.fromkeys(map(tuple, outbound_states[1:])):
            if state not in self.pose_gains:
                self.pose_gains[state] = self.pose_gain(state)
            ids, gain = self.pose_gains[state]
            best[ids] = np.maximum(best[ids], gain)
        return float(best.sum() * VOXEL_M ** 2)
