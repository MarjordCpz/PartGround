#!/usr/bin/env python3
"""Audit geometric and part-inventory consistency between manifest.json and exported gt.blend."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_eval import export_glb, norm_name, parts_of  # noqa: E402


def audit_one(gt_dir, glb_cache):
    uid = os.path.basename(gt_dir.rstrip("/"))
    rec = {"task_id": uid}
    try:
        with open(os.path.join(gt_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as e:
        return {**rec, "error": f"manifest: {e}"}
    blend = os.path.join(gt_dir, "gt.blend")
    if not os.path.exists(blend):
        return {**rec, "error": "no gt.blend"}
    os.makedirs(glb_cache, exist_ok=True)
    glb = os.path.join(glb_cache, uid + ".glb")
    try:
        if not export_glb(blend, glb, link_unlinked_collections=True):
            return {**rec, "error": "export failed"}
        import trimesh
        scene = trimesh.load(glb, force="scene", process=False)
        parts = parts_of(scene)
    except Exception as e:
        return {**rec, "error": f"parse: {e}"}

    diag = manifest.get("diag_m") or 1.0
    glb_by_name = {}
    dup_in_glb = set()
    for n, m, _mats in parts:
        nm = norm_name(n)
        if nm in glb_by_name:
            dup_in_glb.add(nm)
        glb_by_name.setdefault(nm, m)

    mparts = manifest.get("parts", [])
    seen_manifest = set()
    dup_in_manifest = set()
    for p in mparts:
        nm = norm_name(p["name"])
        if nm in seen_manifest:
            dup_in_manifest.add(nm)
        seen_manifest.add(nm)

    rec["n_manifest_parts"] = len(mparts)
    rec["n_glb_parts"] = len(parts)

    missing, dim_errs, center_shifts, vert_ratios = [], [], [], []
    worst = {"rel_dims": (0.0, None), "center": (0.0, None)}
    matched = 0
    for p in mparts:
        name = norm_name(p["name"])
        gm = glb_by_name.get(name)
        if gm is None:
            missing.append(p["name"])
            continue
        matched += 1
        md = sorted(float(x) for x in p.get("dims", [0, 0, 0]))
        gd = sorted(float(x) for x in (gm.bounds[1] - gm.bounds[0]))
        rels = [abs(a - b) / max(1e-9, b) for a, b in zip(md, gd)]
        rmax = max(rels) if rels else 0.0
        dim_errs.append(rmax)
        if rmax > worst["rel_dims"][0]:
            worst["rel_dims"] = (rmax, {"part": p["name"], "manifest": md, "glb": gd})
        c = p.get("center")
        if c and len(c) == 3:
            expected = np.array([c[0], c[2], -c[1]])
            actual = (gm.bounds[0] + gm.bounds[1]) / 2
            shift = float(np.linalg.norm(expected - actual)) / max(1e-9, diag)
            center_shifts.append(shift)
            if shift > worst["center"][0]:
                worst["center"] = (shift, {"part": p["name"],
                                           "expected": expected.round(4).tolist(),
                                           "actual": actual.round(4).tolist()})
        v = p.get("verts")
        if v:
            vert_ratios.append(len(gm.vertices) / max(1, int(v)))

    rec.update({
        "matched": matched,
        "missing_in_glb": missing,
        "duplicate_in_manifest": sorted(dup_in_manifest),
        "duplicate_in_glb": sorted(dup_in_glb),
        "extra_in_glb": sorted(set(glb_by_name) - seen_manifest),
        "max_rel_dims_err": round(max(dim_errs), 4) if dim_errs else None,
        "mean_rel_dims_err": round(float(np.mean(dim_errs)), 4) if dim_errs else None,
        "max_center_shift": round(max(center_shifts), 4) if center_shifts else None,
        "mean_center_shift": round(float(np.mean(center_shifts)), 4) if center_shifts else None,
        "verts_ratio_min": round(min(vert_ratios), 3) if vert_ratios else None,
        "verts_ratio_max": round(max(vert_ratios), 3) if vert_ratios else None,
        "worst": worst,
    })
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--glb-cache", default="/tmp/gt_audit_glb")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gt_root = os.path.join(args.root, "data", "gt")
    tasks = [os.path.join(gt_root, d) for d in sorted(os.listdir(gt_root))
             if os.path.isdir(os.path.join(gt_root, d))]
    print(f"Auditing {len(tasks)} reference tasks (workers={args.workers})")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(audit_one, t, args.glb_cache): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 10 == 0:
                print(f"[{i}/{len(tasks)}]")

    DIM_T, CEN_T = 0.05, 0.02
    flagged, errors, clean = [], [], []
    for r in results:
        if r.get("error"):
            errors.append(r)
        elif (r.get("missing_in_glb")
              or r.get("duplicate_in_manifest")
              or r.get("duplicate_in_glb")
              or (r.get("max_rel_dims_err") or 0) > DIM_T
              or (r.get("max_center_shift") or 0) > CEN_T):
            flagged.append(r)
        else:
            clean.append(r)

    summary = {
        "thresholds": {"rel_dims": DIM_T, "center_shift": CEN_T},
        "n_tasks": len(tasks), "n_clean": len(clean),
        "n_flagged": len(flagged), "n_error": len(errors),
        "flagged": sorted(flagged, key=lambda r: -(r.get("max_rel_dims_err") or 0)),
        "errors": errors,
        "clean_ids": [r["task_id"] for r in clean],
    }
    out = args.out or os.path.join(args.root, "data", "audit",
                                   "gt_consistency_scan.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print(f"\nTotal: {len(tasks)} | Clean: {len(clean)} | Flagged: {len(flagged)} | Error: {len(errors)}")
    for r in summary["flagged"][:15]:
        wd = r["worst"]["rel_dims"]
        print(f"  {r['task_id'][:8]} dims_err={r['max_rel_dims_err']} "
              f"center={r['max_center_shift']} missing={len(r['missing_in_glb'])} "
              f"dup_manifest={len(r['duplicate_in_manifest'])} "
              f"dup_glb={len(r['duplicate_in_glb'])} "
              f"worst_dim={wd[1]['part'] if wd[1] else '-'}")
    print("Report:", out)


if __name__ == "__main__":
    main()
