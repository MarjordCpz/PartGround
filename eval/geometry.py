#!/usr/bin/env python3
"""Geometric primitives for surface sampling, Chamfer distance, voxel occupancy, and pose error."""
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def sample_points(mesh, n=2000, seed=0):
    """Draw deterministic area-weighted surface samples from a triangle mesh."""
    if len(mesh.faces) == 0:
        return np.asarray(mesh.vertices)
    areas = mesh.area_faces
    total = float(areas.sum())
    if total <= 0:
        return np.asarray(mesh.vertices)
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(areas) / total
    fi = np.searchsorted(cdf, rng.random(n), side="right")
    fi = np.minimum(fi, len(mesh.faces) - 1)
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[fi]]
    r1 = rng.random(n)
    r2 = rng.random(n)
    sr1 = np.sqrt(r1)[:, None]
    r2 = r2[:, None]
    pts = (1.0 - sr1) * tri[:, 0] + (sr1 * (1.0 - r2)) * tri[:, 1] + (sr1 * r2) * tri[:, 2]
    return pts


def chamfer(P, Q):
    """Compute symmetric Chamfer distance as the sum of bidirectional mean nearest-neighbor distances."""
    tq = cKDTree(Q)
    tp = cKDTree(P)
    d1 = tq.query(P)[0].mean()
    d2 = tp.query(Q)[0].mean()
    return float(d1 + d2), float(d1), float(d2)


def fscore(P, Q, taus):
    """Compute precision, recall, and F-score at distance thresholds taus."""
    tq = cKDTree(Q)
    tp = cKDTree(P)
    d1 = tq.query(P)[0]
    d2 = tp.query(Q)[0]
    out = {}
    for t in taus:
        prec = (d1 < t).mean()
        rec = (d2 < t).mean()
        f = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out[t] = {"precision": float(prec), "recall": float(rec), "f": float(f)}
    return out


def occupancy(mesh, grid_min, pitch, shape, n=4000):
    """Rasterize sampled surface points onto a boolean voxel grid."""
    pts = sample_points(mesh, n)
    cells = (pts - grid_min) / pitch
    nearest = np.rint(cells)
    cells = np.where(np.abs(cells - nearest) < 1e-9, nearest, cells)
    idx = np.floor(cells).astype(int)
    occ = np.zeros(shape, dtype=bool)
    valid = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    occ[tuple(idx[valid].T)] = True
    return occ


def voxel_iou(mesh_a, mesh_b, pitch, dilate=1):
    """Compute dilated surface-occupancy IoU on a shared voxel grid."""
    from scipy.ndimage import binary_dilation
    bounds = np.vstack([mesh_a.bounds, mesh_b.bounds])
    grid_min = bounds.reshape(-1, 3).min(axis=0) - pitch
    grid_max = bounds.reshape(-1, 3).max(axis=0) + pitch
    shape = tuple(np.ceil((grid_max - grid_min) / pitch).astype(int) + 1)
    if np.prod(shape) > 200 ** 3:
        pitch = (grid_max - grid_min).max() / 128
        shape = tuple(np.ceil((grid_max - grid_min) / pitch).astype(int) + 1)
    oa = occupancy(mesh_a, grid_min, pitch, shape)
    ob = occupancy(mesh_b, grid_min, pitch, shape)
    if dilate > 0:
        oa = binary_dilation(oa, iterations=dilate)
        ob = binary_dilation(ob, iterations=dilate)
    inter = (oa & ob).sum()
    union = (oa | ob).sum()
    return float(inter / union) if union > 0 else 0.0


def _flood_solid(occ):
    """Fill interior voxels by flood-filling exterior background from grid borders."""
    try:
        from scipy.ndimage import label
        lbl, _n = label(~occ)
        border = np.unique(np.concatenate([
            lbl[0, :, :].ravel(), lbl[-1, :, :].ravel(),
            lbl[:, 0, :].ravel(), lbl[:, -1, :].ravel(),
            lbl[:, :, 0].ravel(), lbl[:, :, -1].ravel()]))
        border = border[border > 0]
        exterior = np.isin(lbl, border)
        interior = (~occ) & (~exterior)
        return occ | interior
    except Exception:
        return None


def solid_grids_global(parts, pitch, pad=2):
    """Construct filled voxel occupancy grids on a shared scene grid for penetration measurement."""
    from scipy.ndimage import binary_dilation
    bounds = np.vstack([m.bounds for _, m in parts])
    grid_min = bounds.reshape(-1, 3).min(axis=0) - pad * pitch
    grid_max = bounds.reshape(-1, 3).max(axis=0) + pad * pitch
    shape = tuple(np.ceil((grid_max - grid_min) / pitch).astype(int) + 1)
    if max(shape) > 256:
        pitch = (grid_max - grid_min).max() / 192
        shape = tuple(np.ceil((grid_max - grid_min) / pitch).astype(int) + 1)
    grids = []
    for _name, mesh in parts:
        occ = occupancy(mesh, grid_min, pitch, shape, n=4000)
        occ_d = binary_dilation(occ, iterations=1)
        solid = _flood_solid(occ_d)
        bbox_vol = float(np.prod(np.maximum(mesh.extents, 1e-9)))
        if solid is None or solid.sum() * pitch ** 3 > 0.95 * bbox_vol:
            solid = binary_dilation(occ, iterations=2)
        grids.append(solid)
    return grids, grid_min, shape


def kabsch(P, Q):
    """Compute proper orthogonal matrix R minimizing ||P @ R.T - Q||_F for centered point sets."""
    H = P.T @ Q
    U, _s, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def geodesic_deg(R):
    """Return the geodesic rotation angle of R in degrees."""
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pca_frame(pts):
    """Return ascending covariance eigenvalues and eigenvectors of centered points."""
    c = pts - pts.mean(axis=0)
    cov = c.T @ c / max(1, len(pts))
    w, V = np.linalg.eigh(cov)
    return V, w


def estimate_rotation(gen_pts, gt_pts, icp_iters=10, eig_ratio_min=1.2,
                      cyl_ratio_min=1.2):
    """Estimate the proper rotation aligning centered reference samples to centered predicted samples."""
    P = np.asarray(gen_pts, dtype=float)
    Q = np.asarray(gt_pts, dtype=float)
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    Vp, _wp = pca_frame(Pc)
    Vq, wq = pca_frame(Qc)
    ratio = float(wq[-1] / max(wq[0], 1e-12))
    if ratio < eig_ratio_min:
        return None, {"degenerate": True, "degenerate_reason": "sphere",
                      "eig_ratio": ratio}
    ratio_cyl = float(wq[1] / max(wq[0], 1e-12))
    if ratio_cyl < cyl_ratio_min:
        return None, {"degenerate": True, "degenerate_reason": "cyl",
                      "eig_ratio": ratio, "eig_ratio_cyl": ratio_cyl}
    det_fix = np.sign(np.linalg.det(Vp) * np.linalg.det(Vq))
    best_R, best_c = None, np.inf
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                if sx * sy * sz != det_fix:
                    continue
                R = Vp @ np.diag([sx, sy, sz]) @ Vq.T
                Qr = Qc @ R.T
                cd, _, _ = chamfer(Qr, Pc)
                if cd < best_c:
                    best_c, best_R = cd, R
    R = best_R
    tree = cKDTree(Pc)
    for _ in range(icp_iters):
        Qr = Qc @ R.T
        idx = tree.query(Qr)[1]
        R = kabsch(Qr, Pc[idx]) @ R
    return R, {"degenerate": False, "eig_ratio": ratio}


def relative_pose_errors(entries, diag):
    """Compute pairwise relative translation, log-scale, and geodesic rotation errors."""
    dt, ds, dR = [], [], []
    for a, b in combinations(range(len(entries)), 2):
        ca, da, cga, dga, Ra = entries[a]
        cb, db, cgb, dgb, Rb = entries[b]
        dt.append(float(np.linalg.norm((ca - cb) - (cga - cgb)) / max(diag, 1e-12)))
        r_gen = max(da, 1e-12) / max(db, 1e-12)
        r_gt = max(dga, 1e-12) / max(dgb, 1e-12)
        ds.append(float(abs(np.log(r_gen / r_gt))))
        if Ra is not None and Rb is not None:
            dR.append(geodesic_deg(Ra @ Rb.T))
    return {"dt": dt, "ds": ds, "dR_deg": dR,
            "n_combos": len(dt), "n_dR_combos": len(dR)}


def penetration_stats(parts, pitch):
    """Count pairwise surface-grid intersections exceeding 27 voxels as an auxiliary diagnostic."""
    res = []
    n = len(parts)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = parts[i][1], parts[j][1]
            bounds = np.vstack([a.bounds, b.bounds])
            grid_min = bounds.reshape(-1, 3).min(axis=0) - pitch
            grid_max = bounds.reshape(-1, 3).max(axis=0) + pitch
            shape = tuple(np.ceil((grid_max - grid_min) / pitch).astype(int) + 1)
            if np.prod(shape) > 250 ** 3 or np.prod(shape) == 0:
                continue
            oa = occupancy(a, grid_min, pitch, shape, n=1500)
            ob = occupancy(b, grid_min, pitch, shape, n=1500)
            inter = int((oa & ob).sum())
            if inter >= 27:
                res.append({"pair": [parts[i][0], parts[j][0]],
                            "inter_voxels": inter,
                            "approx_depth": float(inter ** (1 / 3) * pitch)})
    return res


def floater_parts(parts, eps):
    """Identify parts whose subsampled vertices lie farther than eps from all other parts."""
    if len(parts) < 2:
        return []
    floaters = []
    for i, (name, mesh) in enumerate(parts):
        mind = 1e9
        own = np.asarray(mesh.vertices[:: max(1, len(mesh.vertices) // 300)])
        for j, (_name2, other) in enumerate(parts):
            if i == j:
                continue
            ov = np.asarray(other.vertices[:: max(1, len(other.vertices) // 300)])
            d = cKDTree(ov).query(own)[0].min()
            mind = min(mind, d)
        if mind > eps:
            floaters.append({"part": name, "min_dist": float(mind)})
    return floaters
