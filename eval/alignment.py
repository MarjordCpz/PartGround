"""Single whole-object rigid registration shared across all predicted components."""
from itertools import permutations, product
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
import trimesh

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from geometry import sample_points

ALIGNMENT_VERSION = "whole-object-pca-icp-v1"
SAMPLE_COUNT = 2000
MAX_ITERATIONS = 30
RELATIVE_TOLERANCE = 1e-7


def _apply(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def _rigid_fit(source, target):
    """Least-squares proper rotation and translation for paired point sets."""
    cs, ct = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - cs).T @ (target - ct))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = ct - rotation @ cs
    return transform


def _axis_rotations():
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, order] @ np.diag(signs)
            if np.linalg.det(rotation) > 0:
                yield rotation


def register_points(source, target, max_iterations=MAX_ITERATIONS):
    """Estimate one shared SE(3) transform from whole-object surface samples."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    for points in (source, target):
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            raise ValueError("Whole-object registration needs at least 3 3D points")
        if not np.isfinite(points).all():
            raise ValueError("Non-finite whole-object registration input")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    cs, ct = source.mean(axis=0), target.mean(axis=0)
    scale = max(float(np.linalg.norm(np.ptp(target, axis=0))), 1e-12)
    tolerance = scale * RELATIVE_TOLERANCE
    target_tree = cKDTree(target)

    def loss(points):
        return float(target_tree.query(points)[0].mean()
                     + cKDTree(points).query(target)[0].mean())

    def frame(points):
        _, axes = np.linalg.eigh(np.cov(points.T))
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        return axes

    sf, tf = frame(source), frame(target)
    candidates = [np.eye(4)]
    rotations = list(_axis_rotations())
    for rotation in [np.eye(3)] + rotations + [tf @ r @ sf.T for r in rotations]:
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = ct - rotation @ cs
        if not any(np.allclose(transform, t, atol=1e-12, rtol=0) for t in candidates):
            candidates.append(transform)

    before = loss(source)
    best_loss, best_transform = before, np.eye(4)
    best_start, best_iteration = 0, 0
    for start_index, initial in enumerate(candidates):
        transform = initial.copy()
        points = _apply(source, transform)
        previous = None
        for iteration in range(max_iterations + 1):
            value = loss(points)
            if value < best_loss - tolerance:
                best_loss, best_transform = value, transform.copy()
                best_start, best_iteration = start_index, iteration
            if iteration == max_iterations or (previous is not None and abs(previous - value) <= tolerance):
                break
            previous = value
            forward = target_tree.query(points)[1]
            backward = cKDTree(points).query(target)[1]
            update = _rigid_fit(np.vstack((points, points[backward])),
                                np.vstack((target[forward], target)))
            transform = update @ transform
            points = _apply(source, transform)

    return best_transform, {
        "method": ALIGNMENT_VERSION,
        "transform": best_transform.tolist(),
        "source_samples": len(source), "target_samples": len(target),
        "n_initializations": len(candidates), "max_iterations": max_iterations,
        "relative_tolerance": RELATIVE_TOLERANCE,
        "selected_start": best_start, "selected_iteration": best_iteration,
        "sample_chamfer_before": before, "sample_chamfer_after": best_loss,
        "per_part_alignment": False,
    }


def align_parts(gen_parts, gt_parts):
    """Return copied predicted parts transformed by one shared whole-object rigid map."""
    gen_all = trimesh.util.concatenate([m for _, m, _ in gen_parts])
    gt_all = trimesh.util.concatenate([m for _, m, _ in gt_parts])
    transform, record = register_points(sample_points(gen_all, SAMPLE_COUNT),
                                         sample_points(gt_all, SAMPLE_COUNT))
    aligned = []
    for name, mesh, materials in gen_parts:
        moved = mesh.copy()
        moved.apply_transform(transform)
        aligned.append((name, moved, materials))
    record["sample_seed"] = 0
    return aligned, record
