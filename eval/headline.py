#!/usr/bin/env python3
"""Object, part, material, and inter-part assembly metrics for PartGround."""
from itertools import combinations
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from geometry import (estimate_rotation, relative_pose_errors, sample_points,
                      solid_grids_global, voxel_iou)
from materials import (dominant_params, effective_params_from_mats,
                       effective_params_from_texture, params_from_pbr,
                       part_material_score, select_gt_material)

CONTACT_PROTOCOL = "contact_v2"


def _base_name(n):
    return n.strip()


def _concat(meshes):
    import trimesh as _tm
    return _tm.util.concatenate(meshes)


def _part_f1(matches, m, n, thresholds=(0.10, 0.25, 0.5, 0.75)):
    table = {}
    raw_f1s = []
    for t in thresholds:
        tp = sum(1 for (_i, _j, _s, iou) in matches if iou >= t)
        p = tp / max(1, m)
        r = tp / max(1, n)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        raw_f1s.append(f1)
        table[str(t)] = {"precision": round(p, 4), "recall": round(r, 4),
                         "f1": round(f1, 4)}
    mean_f1 = round(float(np.mean(raw_f1s)), 4) if raw_f1s else 0.0
    return table, mean_f1


def _gen_part_params(gen_parts):
    """Extract representative PBR parameters per predicted part as an index-aligned list."""
    out = []
    for (_nm, _m, mats) in gen_parts:
        p = dominant_params(mats)
        if p.get("has_texture"):
            eff = effective_params_from_mats(mats)
            for k in ("base_color", "metallic", "roughness"):
                if eff.get(k) is not None:
                    p[k] = eff[k]
        out.append(p)
    return out


def _gt_params_from_exported_mat(pick):
    """Extract reference PBR parameters from an exported material with texture reduction."""
    tp = params_from_pbr(pick)
    if tp.get("has_texture"):
        eff = effective_params_from_texture(pick)
        if getattr(pick, "baseColorTexture", None) is not None:
            tp["base_color"] = eff["base_color"]
        if getattr(pick, "metallicRoughnessTexture", None) is not None:
            tp["roughness"] = eff["roughness"]
            tp["metallic"] = eff["metallic"]
    return tp


def _b_material(matches, gen_parts, gt_parts, manifest, materials_degraded=False):
    if materials_degraded:
        return {
            "B_material": None,
            "B_material_area": None,
            "B_material_coverage": 0.0,
            "B_material_n_scored": 0,
            "mean_dE00": None,
            "mean_dr_oct": None,
            "mean_dm": None,
            "materials_degraded": True,
        }

    gen_params = _gen_part_params(gen_parts)
    gt_mats = manifest.get("materials", {})
    gt_part_mat = {}
    gt_part_mat_lower = {}
    for p in manifest.get("parts", []):
        key = _base_name(p["name"])
        mat_name = p["materials"][0] if p.get("materials") else None
        gt_part_mat[key] = mat_name
        gt_part_mat_lower.setdefault(key.lower(), mat_name)

    scores, weights, dEs, drs, dms = [], [], [], [], []
    for (pi, gi, _s, _iou) in matches:
        tn, tmesh, tmats = gt_parts[gi]
        tn_clean = _base_name(tn)
        if tn_clean in gt_part_mat:
            gt_mat_name = gt_part_mat[tn_clean]
        else:
            gt_mat_name = gt_part_mat_lower.get(tn_clean.lower())

        valid_tmats = [m for m in (tmats or []) if m is not None]
        if valid_tmats:
            pick = select_gt_material(valid_tmats, prefer_name=gt_mat_name)
            tp = _gt_params_from_exported_mat(pick) if pick is not None else {}
        elif gt_mat_name and gt_mat_name in gt_mats:
            entry = gt_mats[gt_mat_name] or {}
            tp = dict(entry.get("params", {}) or {})
        elif gt_mat_name is None:
            tp = params_from_pbr(None)
        else:
            tp = {}

        gparam = gen_params[pi] if 0 <= pi < len(gen_params) else None
        r = part_material_score(gparam, tp)
        if r is None:
            continue
        scores.append(r["score"])
        weights.append(float(tmesh.area))
        dEs.append(r["dE00"])
        drs.append(r["dr_oct"])
        dms.append(r["dm"])

    n_m = len(matches)
    cov = len(scores) / max(1, n_m)
    w = np.asarray(weights)
    return {
        "B_material": round(float(np.mean(scores)), 4) if scores else None,
        "B_material_area": (round(float(np.average(scores, weights=w)), 4)
                            if scores and w.sum() > 0 else None),
        "B_material_coverage": round(cov, 4),
        "B_material_n_scored": len(scores),
        "mean_dE00": round(float(np.mean(dEs)), 3) if dEs else None,
        "mean_dr_oct": round(float(np.mean(drs)), 4) if drs else None,
        "mean_dm": round(float(np.mean(dms)), 4) if dms else None,
    }


def _auc(errors, e_max):
    """Compute truncated normalized CDF integral 1 - E[min(e, e_max)] / e_max."""
    if not errors:
        return None
    return round(1.0 - float(np.mean([min(e, e_max) for e in errors])) / e_max, 4)


def _delta_auc(matches, gen_parts, gt_parts, diag, n_sample=2000):
    if len(matches) < 2:
        return {"delta_auc": None, "note": "n_matches<2",
                "delta_t_median": None, "delta_t_auc": None,
                "delta_s_median": None, "delta_s_auc": None,
                "delta_R_median_deg": None, "delta_R_auc": None,
                "rotation_coverage": 0.0,
                "rotation_degenerate_sphere": 0, "rotation_degenerate_cyl": 0}
    entries = []
    n_reliable = 0
    n_deg_sphere, n_deg_cyl = 0, 0
    for (pi, gi, _s, _iou) in matches:
        P = sample_points(gen_parts[pi][1], n_sample)
        Q = sample_points(gt_parts[gi][1], n_sample)
        c_gen, c_gt = P.mean(axis=0), Q.mean(axis=0)
        d_gen = float(np.linalg.norm(gen_parts[pi][1].extents))
        d_gt = float(np.linalg.norm(gt_parts[gi][1].extents))
        R, info = estimate_rotation(P, Q, icp_iters=10)
        if R is not None:
            n_reliable += 1
        elif info.get("degenerate_reason") == "cyl":
            n_deg_cyl += 1
        else:
            n_deg_sphere += 1
        entries.append((c_gen, d_gen, c_gt, d_gt, R))
    rel = relative_pose_errors(entries, diag)
    auc_t = _auc(rel["dt"], 0.1)
    auc_R = _auc(rel["dR_deg"], 20.0)
    auc_s = _auc(rel["ds"], float(np.log(1.5)))
    aucs = [a for a in (auc_t, auc_R, auc_s) if a is not None]
    return {
        "delta_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "delta_t_median": round(float(np.median(rel["dt"])), 5) if rel["dt"] else None,
        "delta_t_auc": auc_t,
        "delta_s_median": round(float(np.median(rel["ds"])), 5) if rel["ds"] else None,
        "delta_s_auc": auc_s,
        "delta_R_median_deg": (round(float(np.median(rel["dR_deg"])), 3)
                               if rel["dR_deg"] else None),
        "delta_R_auc": auc_R,
        "rotation_coverage": round(n_reliable / max(1, len(matches)), 4),
        "rotation_degenerate_sphere": n_deg_sphere,
        "rotation_degenerate_cyl": n_deg_cyl,
        "n_combos": rel["n_combos"], "n_dR_combos": rel["n_dR_combos"],
    }


def _expen(matches, gen_parts, gt_parts, diag, slack=0.005):
    if len(matches) < 2:
        return {
            "expen_mean": None,
            "expen_max": None,
            "expen_n_pairs": 0,
            "expen_n_excess_pairs": 0,
            "expen_gt_baseline": [],
        }
    pitch = diag / 64.0
    gen_grids, _gmin, _ = solid_grids_global(
        [(nm, m) for nm, m, _ in gen_parts], pitch, pad=2)
    gt_grids, _gmin2, _ = solid_grids_global(
        [(nm, m) for nm, m, _ in gt_parts], pitch, pad=2)
    Vg = [int(g.sum()) for g in gen_grids]
    Vt = [int(g.sum()) for g in gt_grids]
    es, r_stars = [], []
    for a, b in combinations(range(len(matches)), 2):
        pi, gi = matches[a][0], matches[a][1]
        pk, gl = matches[b][0], matches[b][1]
        inter = int((gen_grids[pi] & gen_grids[pk]).sum())
        r_ik = inter / max(1, min(Vg[pi], Vg[pk]))
        inter_gt = int((gt_grids[gi] & gt_grids[gl]).sum())
        r_jl = inter_gt / max(1, min(Vt[gi], Vt[gl]))
        r_stars.append(round(float(r_jl), 6))
        es.append(max(0.0, r_ik - r_jl - slack))
    return {
        "expen_mean": round(float(np.mean(es)), 6) if es else None,
        "expen_max": round(float(np.max(es)), 6) if es else None,
        "expen_n_pairs": len(es),
        "expen_n_excess_pairs": int(sum(1 for e in es if e > 0)),
        "expen_gt_baseline": r_stars,
    }


def _contact_f_auc(matches, gen_parts, gt_parts, diag,
                   eps_fracs=(0.0025, 0.005, 0.01), n_surface=1500):
    """Compute ContactF-AUC over threshold-matched symmetric surface-sampled contact graphs."""
    n = len(gt_parts)
    gt_pts = [sample_points(mesh, n_surface, seed=0) for _nm, mesh, _mats in gt_parts]
    gt_trees = [cKDTree(p) for p in gt_pts]
    dmin_gt = {}
    for j in range(n):
        for l in range(j + 1, n):
            dmin_gt[(j, l)] = float(gt_trees[l].query(gt_pts[j])[0].min())

    eps_005 = 0.005 * diag
    gt_edges_005 = {
        tuple(sorted((gt_parts[j][0], gt_parts[l][0])))
        for (j, l), d in dmin_gt.items() if d < eps_005
    }
    n_edges = len(gt_edges_005)
    g2t = {pi: gi for (pi, gi, _s, _iou) in matches}
    pts = {i: sample_points(gen_parts[i][1], n_surface, seed=0) for i in g2t}
    trees = {i: cKDTree(p) for i, p in pts.items()}
    dmin = {}
    for i, k in combinations(sorted(g2t), 2):
        dmin[(i, k)] = float(trees[k].query(pts[i])[0].min())
    by_eps, f1s = {}, []
    for frac in dict.fromkeys((*eps_fracs, 0.005)):
        eps = frac * diag
        gt_e = {
            tuple(sorted((gt_parts[j][0], gt_parts[l][0])))
            for (j, l), d in dmin_gt.items() if d < eps
        }
        edges = set()
        for (i, k), d in dmin.items():
            if d < eps and i in g2t and k in g2t:
                edges.add(tuple(sorted((gt_parts[g2t[i]][0], gt_parts[g2t[k]][0]))))
        if not gt_e and not edges:
            p, r, f1 = 1.0, 1.0, 1.0
        elif not gt_e or not edges:
            p = 1.0 if not edges else 0.0
            r = 1.0 if not gt_e else 0.0
            f1 = 0.0
        else:
            tp = len(gt_e & edges)
            fp = len(edges - gt_e)
            fn = len(gt_e - edges)
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        by_eps[str(frac)] = {"precision": round(p, 4), "recall": round(r, 4),
                             "f1": round(f1, 4),
                             "n_gt_edges": len(gt_e), "n_pred_edges": len(edges)}
        if frac in eps_fracs:
            f1s.append(f1)
    valid = n_edges >= 5
    result = {"contact_protocol": CONTACT_PROTOCOL,
              "contact_sample_count": n_surface, "contact_sample_seed": 0,
              "contact_valid_for_auc": valid,
              "contact_f_auc": round(float(np.mean(f1s)), 4) if valid else None,
              "contact_f1@0.005D": by_eps["0.005"]["f1"],
              "contact_f_by_eps": by_eps, "n_gt_edges": n_edges}
    if not valid:
        result["note"] = "insufficient_data"
    return result


def compute_headline(matches, missing_gt, extra_gen, gen_parts, gt_parts,
                     manifest, diag, IOU, materials_degraded=False):
    """Compute whole-object, part, material, and relational headline metrics."""
    t0 = time.time()
    m, n = len(gen_parts), len(gt_parts)
    n_m = len(matches)
    out = {"n_matches": n_m, "n_gen_parts": m, "n_gt_parts": n,
           "missing_gt": len(missing_gt), "extra_gen": len(extra_gen)}

    try:
        if m > 0 and n > 0:
            gen_all = _concat([mm for _nm, mm, _ in gen_parts])
            gt_all = _concat([mm for _nm, mm, _ in gt_parts])
            out["iou_global"] = round(voxel_iou(gen_all, gt_all, pitch=diag / 64.0,
                                                dilate=1), 4)
        else:
            out["iou_global"] = None
    except Exception as e:
        out["iou_global"] = None
        out["iou_global_error"] = f"{type(e).__name__}: {e}"

    f1_tab, m_part_f1 = _part_f1(matches, m, n)
    out["part_f1@iou0.10"] = f1_tab["0.1"]["f1"]
    out["part_f1@iou0.25"] = f1_tab["0.25"]["f1"]
    out["part_f1@iou0.5"] = f1_tab["0.5"]["f1"]
    out["part_f1@iou0.75"] = f1_tab["0.75"]["f1"]
    out["mPart_F1"] = m_part_f1
    out["part_f1_by_threshold"] = f1_tab

    sq = float(np.mean([iou for (_i, _j, _s, iou) in matches])) if n_m > 0 else 0.0
    rq = n_m / (n_m + 0.5 * len(extra_gen) + 0.5 * len(missing_gt)) \
        if (n_m + len(extra_gen) + len(missing_gt)) > 0 else 0.0
    out["SQ"] = round(sq, 4)
    out["RQ"] = round(rq, 4)
    out["PQ"] = round(sq * rq, 4)

    try:
        out.update(_b_material(matches, gen_parts, gt_parts, manifest,
                               materials_degraded=materials_degraded))
    except Exception as e:
        out.update({"B_material": None, "B_material_area": None,
                    "B_material_coverage": 0.0,
                    "B_material_error": f"{type(e).__name__}: {e}"})

    try:
        out.update(_delta_auc(matches, gen_parts, gt_parts, diag))
    except Exception as e:
        out.update({"delta_auc": None,
                    "delta_auc_error": f"{type(e).__name__}: {e}"})

    try:
        out.update(_expen(matches, gen_parts, gt_parts, diag))
    except Exception as e:
        out.update({"expen_mean": None, "expen_max": None,
                    "expen_error": f"{type(e).__name__}: {e}"})

    try:
        out.update(_contact_f_auc(matches, gen_parts, gt_parts, diag))
    except Exception as e:
        out.update({"contact_f_auc": None,
                    "contact_f1@0.005D": None,
                    "contact_protocol": CONTACT_PROTOCOL,
                    "contact_valid_for_auc": None,
                    "contact_f_error": f"{type(e).__name__}: {e}"})

    out["headline_seconds"] = round(time.time() - t0, 2)
    return out
