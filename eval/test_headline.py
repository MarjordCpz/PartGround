#!/usr/bin/env python3
"""Synthetic unit tests for PartGround headline metrics under fixed semantic correspondence."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

from geometry import (estimate_rotation, floater_parts, geodesic_deg,
                      sample_points, solid_grids_global, voxel_iou)
from headline import compute_headline
from materials import (effective_params_from_texture, log2_roughness_err,
                       normalize, part_material_score)
from run_eval import norm_name

np.random.seed(0)

DIMS = (1.1, 0.6, 0.4)


def box(center, dims=DIMS, mat=None):
    m = trimesh.creation.box(extents=dims)
    knob = trimesh.creation.box(extents=(0.18, 0.18, 0.18))
    knob.apply_translation((-(dims[0] / 2 - 0.09), -(dims[1] / 2 - 0.09),
                            dims[2] / 2 + 0.09))
    m = trimesh.util.concatenate([m, knob])
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, 0.05)
    m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    m.apply_translation(np.asarray(center, dtype=float))
    mats = [mat] if mat is not None else []
    return m, mats


def red_mat():
    return PBRMaterial(baseColorFactor=[0.8, 0.4, 0.2, 1.0],
                       metallicFactor=0.0, roughnessFactor=0.4)


CENTERS = {
    "A": (0.55, 0.3, 0.2),
    "B": (1.65, 0.3, 0.2),
    "C": (2.75, 0.3, 0.2),
    "D": (3.85, 0.3, 0.2),
    "E": (2.8, 0.3, 0.6),
    "F": (3.9, 0.3, 0.6),
}
PART_DIMS = {
    "A": DIMS, "B": DIMS, "C": DIMS, "D": DIMS,
    "E": (0.7, 0.6, 0.4), "F": (0.7, 0.6, 0.4),
}
GT_EDGES = [["A", "B"], ["B", "C"], ["C", "D"], ["C", "E"], ["D", "F"]]


def make_manifest():
    ext = (4.4, 0.6, 0.98)
    diag = float(np.linalg.norm(ext))
    return {
        "task_id": "synthetic",
        "diag_m": diag,
        "eps_contact": diag * 0.005,
        "parts": [{"name": k, "materials": ["RedPaint"]} for k in CENTERS],
        "materials": {
            "RedPaint": {
                "textures": [],
                "params": {"base_color": [0.8, 0.4, 0.2],
                           "metallic": 0.0, "roughness": 0.4},
            }
        },
        "contact_graph": GT_EDGES,
    }


def make_parts(centers):
    parts = []
    for name, c in centers.items():
        mesh, mats = box(c, dims=PART_DIMS.get(name, DIMS), mat=red_mat())
        parts.append((name, mesh, mats))
    return parts


def match_by_name(gen_parts, gt_parts, diag):
    gt_by_name = {}
    for gi, (n, _, _) in enumerate(gt_parts):
        gt_by_name.setdefault(norm_name(n), gi)
    named_pairs, extra_gen = [], []
    used = set()
    for pi, (gn, _, _) in enumerate(gen_parts):
        gi = gt_by_name.get(norm_name(gn))
        if gi is not None and gi not in used:
            used.add(gi)
            named_pairs.append((pi, gi))
        else:
            extra_gen.append(pi)
    missing_gt = [j for j in range(len(gt_parts)) if j not in used]
    IOU = np.zeros((len(gen_parts), len(gt_parts)))
    matches = []
    for pi, gi in named_pairs:
        iou = voxel_iou(gen_parts[pi][1], gt_parts[gi][1], diag / 64.0)
        IOU[pi, gi] = iou
        matches.append((pi, gi, iou, iou))
    return matches, missing_gt, extra_gen, IOU


def run_headline(gen_parts, gt_parts, manifest):
    diag = manifest["diag_m"]
    matches, missing_gt, extra_gen, IOU = match_by_name(gen_parts, gt_parts, diag)
    h = compute_headline(matches, missing_gt, extra_gen,
                         gen_parts, gt_parts, manifest, diag, IOU)
    return h, matches


def check(cond, msg):
    print(("PASS" if cond else "FAIL"), msg)
    assert cond, msg


def test_perfect():
    manifest = make_manifest()
    gt_parts = make_parts(CENTERS)
    gen_parts = make_parts(CENTERS)
    h, matches = run_headline(gen_parts, gt_parts, manifest)
    check(len(matches) == 6, f"A: 6 matched pairs (got {len(matches)})")
    check(h["part_f1@iou0.10"] == 1.0, f"A: part_f1@0.10=1 (got {h['part_f1@iou0.10']})")
    check(h["part_f1@iou0.25"] == 1.0, f"A: part_f1@0.25=1 (got {h['part_f1@iou0.25']})")
    check(h["part_f1@iou0.5"] == 1.0, f"A: part_f1@0.5=1 (got {h['part_f1@iou0.5']})")
    check(h["part_f1@iou0.75"] == 1.0, f"A: part_f1@0.75=1 (got {h['part_f1@iou0.75']})")
    check(h["mPart_F1"] == 1.0, f"A: mPart_F1=1 (got {h['mPart_F1']})")
    check(h["SQ"] > 0.8, f"A: SQ>0.8 (got {h['SQ']})")
    check(h["RQ"] == 1.0 and abs(h["PQ"] - h["SQ"]) < 1e-6, "A: RQ=1, PQ=SQ")
    check(h["iou_global"] > 0.7, f"A: iou_global>0.7 (got {h['iou_global']})")
    check(h["delta_auc"] is not None and h["delta_auc"] > 0.95,
          f"A: delta_auc>0.95 (got {h['delta_auc']})")
    check(h["delta_t_auc"] > 0.9 and h["delta_s_auc"] == 1.0,
          f"A: delta_t_auc>0.9, delta_s_auc=1 (got {h['delta_t_auc']},{h['delta_s_auc']})")
    check(h["rotation_coverage"] == 1.0, "A: all box rotations reliable")
    check(h["delta_R_auc"] is not None and h["delta_R_auc"] > 0.9,
          f"A: delta_R_auc>0.9 (got {h['delta_R_auc']})")
    check(h["expen_mean"] == 0.0 and h["expen_n_excess_pairs"] == 0,
          f"A: ExPen=0 (got mean={h['expen_mean']}, max={h['expen_max']})")
    check(h["expen_n_pairs"] == 15, f"A: 15 pairs (got {h['expen_n_pairs']})")
    check(len(h["expen_gt_baseline"]) == 15, "A: 15 reference overlap entries")
    check(h["contact_f_auc"] == 1.0, f"A: contact_f_auc=1 (got {h['contact_f_auc']})")
    check(h["contact_valid_for_auc"] and h["n_gt_edges"] == 5,
          "A: surface contact graph has 5 edges and valid AUC")
    check(h["B_material"] == 1.0 and h["B_material_coverage"] == 1.0,
          f"A: B_material=1 (got {h['B_material']}, cov={h['B_material_coverage']})")
    check(h["mean_dE00"] is not None and h["mean_dE00"] < 0.05,
          f"A: near-zero dE00 (got {h['mean_dE00']})")
    return h


def test_shifted():
    manifest = make_manifest()
    gt_parts = make_parts(CENTERS)
    centers = dict(CENTERS)
    centers["C"] = (2.75 + 0.5, 0.3, 0.2)
    gen_parts = make_parts(centers)
    h, matches = run_headline(gen_parts, gt_parts, manifest)
    check(len(matches) == 6, f"B: 6 named matches (got {len(matches)})")
    check(h["part_f1@iou0.10"] >= h["part_f1@iou0.5"] >= h["part_f1@iou0.75"],
          "B: monotonic Part-F1 across thresholds")
    expected_m = round(np.mean([h["part_f1@iou0.10"], h["part_f1@iou0.25"],
                                h["part_f1@iou0.5"], h["part_f1@iou0.75"]]), 4)
    check(abs(h["mPart_F1"] - expected_m) <= 1e-3,
          f"B: mPart_F1={h['mPart_F1']} matches threshold mean {expected_m}")
    check(h["delta_t_auc"] is not None and 0.5 < h["delta_t_auc"] < 0.85,
          f"B: delta_t_auc in (0.5, 0.85) (got {h['delta_t_auc']})")
    check(h["delta_t_median"] < 0.02, f"B: delta_t_median<0.02 (got {h['delta_t_median']})")
    check(h["expen_max"] is not None and h["expen_max"] > 0.15,
          f"B: expen_max>0.15 (got {h['expen_max']})")
    check(h["expen_n_excess_pairs"] >= 1, "B: at least 1 excess penetration pair")
    f1 = h["contact_f_by_eps"]["0.005"]["f1"]
    check(abs(f1 - 0.8) < 0.02, f"B: contact F1=0.8 (got {f1})")
    check(abs(h["contact_f_auc"] - 0.8) < 0.02,
          f"B: contact_f_auc=0.8 (got {h['contact_f_auc']})")
    return h


def test_no_match():
    manifest = make_manifest()
    gt_parts = make_parts(CENTERS)
    gen_parts = make_parts({"X1": (100.0, 0.3, 0.2), "X2": (105.0, 0.3, 0.2)})
    h, matches = run_headline(gen_parts, gt_parts, manifest)
    check(len(matches) == 0, f"C: 0 matches (got {len(matches)})")
    check(h["SQ"] == 0.0 and h["RQ"] == 0.0 and h["PQ"] == 0.0, "C: SQ/RQ/PQ=0")
    check(h["part_f1@iou0.10"] == 0.0 and h["part_f1@iou0.5"] == 0.0
          and h["part_f1@iou0.75"] == 0.0 and h["mPart_F1"] == 0.0,
          "C: all Part-F1 thresholds and mPart_F1 equal 0")
    check(h["B_material"] is None and h["B_material_coverage"] == 0.0,
          "C: B_material null and coverage 0")
    check(h["delta_auc"] is None, "C: delta_auc null")
    check(h["expen_mean"] is None and h["expen_n_pairs"] == 0, "C: expen null")
    check(h["contact_f_auc"] == 0.0, f"C: contact_f_auc=0 (got {h['contact_f_auc']})")
    check(h["iou_global"] is not None and h["iou_global"] < 0.01,
          f"C: iou_global near 0 (got {h['iou_global']})")


def test_single_part():
    manifest = make_manifest()
    manifest["parts"] = [{"name": "A", "materials": ["RedPaint"]}]
    manifest["contact_graph"] = []
    gt_parts = make_parts({"A": CENTERS["A"]})
    gen_parts = make_parts({"A": CENTERS["A"]})
    h, matches = run_headline(gen_parts, gt_parts, manifest)
    check(len(matches) == 1, f"D: 1 match (got {len(matches)})")
    check(h["delta_auc"] is None, "D: delta_auc null when n_matches < 2")
    check(h["expen_mean"] is None and h["expen_n_pairs"] == 0, "D: expen null")
    check(h["contact_f_auc"] is None and h.get("note") == "insufficient_data"
          and not h["contact_valid_for_auc"] and h["n_gt_edges"] == 0,
          "D: contact null + insufficient_data (0 edges)")
    check(h["contact_f1@0.005D"] == 1.0,
          "D: auxiliary single-threshold F1=1 on double-empty graph")
    check(floater_parts([("A", gt_parts[0][1])], 0.01) == [],
          "D: single part reports no floaters")
    check(h["SQ"] > 0.8, f"D: SQ>0.8 (got {h['SQ']})")


def test_rotation_recovery():
    base, _ = box((0, 0, 0))
    ang = np.radians(30)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0],
                   [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    rot = base.copy()
    rot.apply_transform(np.vstack([np.hstack([Rz, np.zeros((3, 1))]), [0, 0, 0, 1]]))
    P = sample_points(rot, 2000)
    Q = sample_points(base, 2000)
    R, info = estimate_rotation(P, Q, icp_iters=10)
    check(R is not None and not info["degenerate"], "R30: non-degenerate")
    err = geodesic_deg(R @ Rz.T)
    check(err < 3.0, f"R30: geodesic error {err:.2f} deg < 3 deg")
    cube = trimesh.creation.box(extents=(1, 1, 1))
    R2, info2 = estimate_rotation(sample_points(cube, 2000), sample_points(cube, 2000))
    check(R2 is None and info2["degenerate"], "Rcube: isotropic cube marked degenerate")
    check(info2.get("degenerate_reason") == "sphere", "Rcube: reason=sphere")
    rod = trimesh.creation.cylinder(radius=0.05, height=2.0, sections=16)
    R3, info3 = estimate_rotation(sample_points(rod, 2000), sample_points(rod, 2000))
    check(R3 is None and info3.get("degenerate_reason") == "cyl",
          f"Rrod: slender cylinder marked cyl degenerate (got {info3})")
    lb, _ = box((0, 0, 0))
    R4, info4 = estimate_rotation(sample_points(lb, 2000), sample_points(lb, 2000))
    check(R4 is not None, f"Rbox: anisotropic box accepted (got {info4})")


def test_material_units():
    same = part_material_score(
        {"base_color": [0.8, 0.4, 0.2], "metallic": 0.0, "roughness": 0.4},
        {"base_color": [0.8, 0.4, 0.2], "metallic": 0.0, "roughness": 0.4},
    )
    check(same is not None and abs(same["score"] - 1.0) < 1e-9, "M: identical -> 1.0")
    r = part_material_score(
        {"base_color": [0.8, 0.4, 0.2], "metallic": 0.0, "roughness": 0.4},
        {"base_color": [0.8, 0.4, 0.2], "metallic": 0.0, "roughness": 0.8},
    )
    check(abs(r["score"] - 0.85) < 1e-9, f"M: dr=1 oct -> 0.85 (got {r['score']})")
    check(abs(log2_roughness_err(0.02, 1.0) - np.log2(50)) < 1e-9, "M: log2 clamp")
    check(part_material_score(
        {"base_color": [0.5] * 3, "metallic": 0.0, "roughness": 0.5},
        {"base_color": "linked", "metallic": "linked", "roughness": "linked"},
    ) is None, "M: linked -> None")
    norm_255 = normalize({"base_color": [204, 26, 26], "metallic": "linked"})
    check(norm_255["base_color"] is not None
          and np.allclose(norm_255["base_color"], [204 / 255.0, 26 / 255.0, 26 / 255.0])
          and norm_255["metallic"] is None,
          f"M: normalize 0-255 RGB (got {norm_255})")
    img = Image.new("RGB", (256, 256), (200, 50, 50))
    mr = Image.new("RGB", (256, 256), (0, 128, 255))
    mat = PBRMaterial(baseColorTexture=img, baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                      metallicRoughnessTexture=mr,
                      metallicFactor=1.0, roughnessFactor=1.0)
    eff = effective_params_from_texture(mat)
    check(eff["base_color"] is not None
          and abs(eff["base_color"][0] - 200 / 255) < 0.02
          and abs(eff["base_color"][1] - 50 / 255) < 0.02,
          f"M: texture reduction base_color (got {eff['base_color']})")
    check(abs(eff["roughness"] - 128 / 255) < 0.02
          and abs(eff["metallic"] - 1.0) < 0.02,
          f"M: texture reduction metallicRoughness (got r={eff['roughness']}, m={eff['metallic']})")


def test_name_correspondence_preserves_placement_error():
    manifest = make_manifest()
    manifest["parts"] = [
        {"name": "A", "materials": ["RedPaint"]},
        {"name": "B", "materials": ["RedPaint"]},
    ]
    gt_parts = make_parts({"A": CENTERS["A"], "B": CENTERS["B"]})
    swapped = make_parts({"A": CENTERS["B"], "B": CENTERS["A"]})
    h, matches = run_headline(swapped, gt_parts, manifest)
    check(len(matches) == 2, f"correspondence: 2 named pairs (got {len(matches)})")
    check(h["part_f1@iou0.5"] == 0.0 and h["SQ"] < 0.1,
          f"correspondence: swapped part positions penalized (F1={h['part_f1@iou0.5']}, SQ={h['SQ']})")


def test_solid_grids():
    a, _ = box((0.55, 0.3, 0.2))
    b_touch, _ = box((1.65, 0.3, 0.2))
    b_over, _ = box((1.15, 0.3, 0.2))
    diag = 4.5
    g1, _, _ = solid_grids_global([("a", a), ("b", b_touch)], diag / 64, pad=2)
    g2, _, _ = solid_grids_global([("a", a), ("b", b_over)], diag / 64, pad=2)
    r_touch = (g1[0] & g1[1]).sum() / min(g1[0].sum(), g1[1].sum())
    r_over = (g2[0] & g2[1]).sum() / min(g2[0].sum(), g2[1].sum())
    check(r_over > r_touch * 2 and r_over > 0.2,
          f"grid: overlap r={r_over:.3f} >> touch r={r_touch:.3f}")


class HeadlineTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_material_units_suite(self):
        test_material_units()

    def test_rotation_recovery_suite(self):
        test_rotation_recovery()

    def test_name_correspondence_suite(self):
        test_name_correspondence_preserves_placement_error()

    def test_solid_grids_suite(self):
        test_solid_grids()

    def test_perfect_suite(self):
        test_perfect()

    def test_shifted_suite(self):
        test_shifted()

    def test_no_match_suite(self):
        test_no_match()

    def test_single_part_suite(self):
        test_single_part()


if __name__ == "__main__":
    test_material_units()
    test_rotation_recovery()
    test_name_correspondence_preserves_placement_error()
    test_solid_grids()
    test_perfect()
    test_shifted()
    test_no_match()
    test_single_part()
    print("\nAll headline unit tests passed.")
