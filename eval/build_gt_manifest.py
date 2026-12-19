#!/usr/bin/env python3
"""Build reference evaluation assets and manifests from prepared task directories."""
import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import occupancy, sample_points  # noqa: E402
from materials import params_from_pbr  # noqa: E402
from run_eval import (_is_materials_degraded, export_glb,  # noqa: E402
                      norm_name, parts_of)


def glb_to_bpy(p):
    p = np.asarray(p, dtype=float)
    return np.array([p[0], -p[2], p[1]])


def build_one(root, task, glb_cache):
    tid = task["id"]
    src_blend = os.path.join(root, "data", "tasks", tid, "asset.blend")
    if not os.path.exists(src_blend):
        return tid, "no asset.blend"

    meta = {}
    meta_path = os.path.join(root, "data", "tasks", tid, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    if meta.get("excluded"):
        return tid, f"excluded task: {meta.get('exclude_reason') or True}"

    gt_dir = os.path.join(root, "data", "gt", tid)
    os.makedirs(gt_dir, exist_ok=True)
    gt_blend = os.path.join(gt_dir, "gt.blend")
    src_stat = os.stat(src_blend)
    need_copy = True
    if os.path.exists(gt_blend):
        gt_stat = os.stat(gt_blend)
        if (gt_stat.st_size, gt_stat.st_mtime_ns) == (src_stat.st_size, src_stat.st_mtime_ns):
            need_copy = False
    if need_copy:
        shutil.copy2(src_blend, gt_blend)

    os.makedirs(glb_cache, exist_ok=True)
    glb = os.path.join(glb_cache, tid + ".glb")
    if not export_glb(gt_blend, glb, link_unlinked_collections=True):
        return tid, "export failed"
    if _is_materials_degraded(glb):
        return tid, "materials degraded during export"

    import trimesh
    scene = trimesh.load(glb, force="scene", process=False)
    parts = parts_of(scene)
    if not parts:
        return tid, "no parts"

    if "parts" in meta:
        meta_parts = meta["parts"] or []
        seen_meta = set()
        dup_meta = set()
        for p in meta_parts:
            nm = norm_name(p["name"])
            if nm in seen_meta:
                dup_meta.add(nm)
            seen_meta.add(nm)
        if dup_meta:
            return tid, f"duplicate meta part names: {sorted(dup_meta)}"
        parts = [(n, m, mats) for n, m, mats in parts if norm_name(n) in seen_meta]
        exported_names = [norm_name(n) for n, _, _ in parts]
        missing = seen_meta - set(exported_names)
        if missing:
            return tid, f"incomplete exported parts: missing {sorted(missing)}"
        if len(exported_names) != len(set(exported_names)):
            dups = sorted({nm for nm in exported_names if exported_names.count(nm) > 1})
            return tid, f"duplicate exported parts: {dups}"

    if len(parts) < 2:
        return tid, f"fewer than 2 parts ({len(parts)})"

    base_frame = getattr(getattr(scene, "graph", None), "base_frame", "world")
    parent_of = {}
    try:
        for edge in scene.graph.to_edgelist():
            if len(edge) >= 2 and edge[0] != base_frame:
                parent_of.setdefault(edge[1], edge[0])
    except Exception:
        pass

    allm = trimesh.util.concatenate([m for _, m, _ in parts])
    lo = np.minimum(glb_to_bpy(allm.bounds[0]), glb_to_bpy(allm.bounds[1]))
    hi = np.maximum(glb_to_bpy(allm.bounds[0]), glb_to_bpy(allm.bounds[1]))
    diag = float(np.linalg.norm(hi - lo))
    eps = round(0.005 * diag, 5)

    new_parts, new_mats = [], {}
    for n, m, mats in parts:
        d_glb = m.bounds[1] - m.bounds[0]
        c_glb = (m.bounds[0] + m.bounds[1]) / 2
        mat_names, has_uv = [], False
        for mt in mats:
            if mt is None:
                continue
            mn = getattr(mt, "name", None)
            key = mn or "Material"
            if key not in mat_names:
                mat_names.append(key)
            if key not in new_mats:
                pbr = params_from_pbr(mt)
                has_bc_tex = getattr(mt, "baseColorTexture", None) is not None
                has_mr_tex = getattr(mt, "metallicRoughnessTexture", None) is not None
                texs = []
                for attr, label in (("baseColorTexture", "albedo"),
                                    ("metallicRoughnessTexture", "metallicRoughness")):
                    img = getattr(mt, attr, None)
                    if img is not None:
                        try:
                            texs.append({"name": getattr(img, "filename", None) or label,
                                         "size": list(img.size)})
                        except Exception:
                            texs.append({"name": label, "size": None})
                new_mats[key] = {
                    "use_nodes": True,
                    "textures": texs,
                    "params": {
                        "base_color": ("linked" if has_bc_tex
                                       else [round(float(x), 4) for x in pbr["base_color"]]),
                        "metallic": ("linked" if has_mr_tex else round(float(pbr["metallic"]), 4)),
                        "roughness": ("linked" if has_mr_tex else round(float(pbr["roughness"]), 4)),
                    },
                }
        new_parts.append({
            "name": n,
            "verts": int(len(m.vertices)),
            "polys": int(len(m.faces)),
            "dims": [round(float(d_glb[0]), 4), round(float(d_glb[2]), 4), round(float(d_glb[1]), 4)],
            "center": [round(float(x), 4) for x in glb_to_bpy(c_glb)],
            "materials": mat_names,
            "uv": has_uv,
            "parent": parent_of.get(n),
        })

    from scipy.spatial import cKDTree
    names = [n for n, _, _ in parts]
    samp = {n: sample_points(m, 1500, seed=0) for n, m, _ in parts}
    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = cKDTree(samp[names[j]]).query(samp[names[i]])[0].min()
            if d < eps:
                edges.append(sorted([names[i], names[j]]))

    pitch = diag / 64
    grid_min = allm.bounds[0] - pitch
    grid_max = allm.bounds[1] + pitch
    shape = tuple(np.ceil((grid_max - grid_min) / pitch).astype(int) + 1)
    occ = occupancy(allm, grid_min, pitch, shape, n=8000)

    def mirror_iou(axis):
        om = np.flip(occ, axis=axis)
        u = (occ | om).sum()
        return round(float((occ & om).sum() / u), 4) if u else 0.0

    manifest = {
        "task_id": tid,
        "source": meta.get("source_blend"),
        "name": meta.get("name") or task.get("name"),
        "cat": meta.get("cat") or task.get("cat"),
        "tier": task.get("tier"),
        "group": task.get("group"),
        "diag_m": round(diag, 4),
        "bbox": {"x": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
                 "y": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
                 "z": [round(float(lo[2]), 4), round(float(hi[2]), 4)]},
        "parts": new_parts,
        "materials": new_mats,
        "contact_graph": edges,
        "symmetry": {"yz_plane": mirror_iou(0), "xz_plane": mirror_iou(2),
                     "_definition": "mirror_voxel_iou(pitch=diag/64)"},
        "eps_contact": eps,
    }
    with open(os.path.join(gt_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return tid, f"ok parts={len(new_parts)} mats={len(new_mats)} edges={len(edges)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="Single task ID to build")
    ap.add_argument("--tasks", "--pilot", dest="tasks", default=None,
                    help="JSON file listing task dictionaries or IDs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--glb-cache", default="/tmp/gt_build_glb")
    ap.add_argument("--root", default=os.path.dirname(HERE))
    args = ap.parse_args()

    if not args.task and not args.tasks:
        ap.error("Specify --task <id> or --tasks <json>")

    if args.task:
        tasks = [{"id": args.task}]
    else:
        with open(args.tasks, encoding="utf-8") as f:
            loaded = json.load(f)
        raw_tasks = loaded["tasks"] if isinstance(loaded, dict) else loaded
        tasks = [{"id": t} if isinstance(t, str) else t for t in raw_tasks]

    root = args.root
    if args.workers > 1 and not args.task:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(build_one, root, t, args.glb_cache): t for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                tid, status = fut.result()
                print(f"[{i}/{len(tasks)}] {tid[:8]} {status}")
    else:
        for t in tasks:
            print(build_one(root, t, args.glb_cache))


if __name__ == "__main__":
    main()
