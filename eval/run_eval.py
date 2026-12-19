#!/usr/bin/env python3
"""Evaluate a predicted Blender scene against a reference asset and manifest."""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
import trimesh

Image.MAX_IMAGE_PIXELS = None

from alignment import ALIGNMENT_VERSION, align_parts
from evaluation_protocol import EVALUATION_VERSION
from geometry import (chamfer, floater_parts, fscore, penetration_stats,
                      sample_points, voxel_iou)
from headline import compute_headline

EXPORT_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_glb.py")


def _safe_remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _file_identity(path):
    if not path or not os.path.isfile(path):
        return None, None
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def _blend_fingerprint(blend_path, link_unlinked_collections=False):
    st = os.stat(blend_path)
    _sz, sha256 = _file_identity(blend_path)
    return {
        "abspath": os.path.abspath(blend_path),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "sha256": sha256,
        "link_unlinked_collections": bool(link_unlinked_collections),
    }


def _is_materials_degraded(glb_path):
    meta_path = glb_path + ".meta.json"
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, encoding="utf-8") as f:
            data = json.load(f)
        return bool(isinstance(data, dict) and data.get("materials_degraded") is True)
    except (OSError, ValueError):
        return False


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json(path, payload):
    clean = _sanitize_json(payload)
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(clean, f, ensure_ascii=False, indent=1, allow_nan=False)
        os.replace(tmp_path, abs_path)
    finally:
        _safe_remove(tmp_path)


def export_glb(blend_path, glb_path, timeout=300, link_unlinked_collections=False):
    """Export blend_path to glb_path atomically with source-fingerprint cache validation."""
    src_meta = glb_path + ".src.json"
    meta_path = glb_path + ".meta.json"
    if os.path.exists(glb_path):
        if os.path.exists(blend_path):
            try:
                fp = _blend_fingerprint(blend_path, link_unlinked_collections=link_unlinked_collections)
                with open(src_meta, encoding="utf-8") as f:
                    cached = json.load(f)
                if (isinstance(cached, dict)
                        and cached.get("abspath") == fp["abspath"]
                        and cached.get("size") == fp["size"]
                        and cached.get("mtime_ns") == fp["mtime_ns"]
                        and cached.get("sha256") == fp["sha256"]
                        and cached.get("link_unlinked_collections") is fp["link_unlinked_collections"]):
                    return True
            except (OSError, ValueError):
                pass
            for pth in (glb_path, src_meta, meta_path):
                _safe_remove(pth)
        else:
            if not os.path.exists(src_meta):
                return True
            return False

    if not os.path.exists(blend_path):
        return False

    os.makedirs(os.path.dirname(os.path.abspath(glb_path)), exist_ok=True)
    token = f"{os.getpid()}.{threading.get_ident()}"
    tmp_glb = f"{glb_path}.tmp.{token}.glb"
    tmp_meta = tmp_glb + ".meta.json"
    tmp_src = f"{src_meta}.tmp.{token}"
    cmd = ["blender", "-b", "--factory-startup", "-noaudio",
           "--python-exit-code", "1", "--python", EXPORT_SCRIPT,
           "--", blend_path, tmp_glb]
    if link_unlinked_collections:
        cmd.append("--link-unlinked-collections")

    try:
        try:
            p = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
        except (OSError, subprocess.SubprocessError):
            return False

        if p.returncode != 0 or not os.path.exists(tmp_glb):
            return False

        fp = _blend_fingerprint(blend_path, link_unlinked_collections=link_unlinked_collections)
        if os.path.exists(tmp_meta):
            os.replace(tmp_meta, meta_path)
        else:
            _safe_remove(meta_path)
        os.replace(tmp_glb, glb_path)
        with open(tmp_src, "w", encoding="utf-8") as f:
            json.dump(fp, f)
        os.replace(tmp_src, src_meta)
        return True
    finally:
        for pth in (tmp_glb, tmp_meta, tmp_src):
            _safe_remove(pth)


def norm_name(n):
    return n.strip().lower()


def _valid_surface_mesh(mesh, min_verts=3):
    if mesh is None or not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
        return False
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if (verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < min_verts
            or not np.issubdtype(verts.dtype, np.number) or not np.isfinite(verts).all()):
        return False
    if (faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1
            or not np.issubdtype(faces.dtype, np.integer)):
        return False
    if int(faces.min()) < 0 or int(faces.max()) >= len(verts):
        return False
    area = float(mesh.area)
    return math.isfinite(area) and area > 0.0


def parts_of(scene, min_verts=3):
    """Extract [(part_name, world_mesh, [primitive_materials])] from a trimesh.Scene."""
    base_frame = getattr(getattr(scene, "graph", None), "base_frame", "world")
    parent_of = {}
    try:
        for edge in scene.graph.to_edgelist():
            if len(edge) >= 2 and edge[0] != base_frame:
                parent_of.setdefault(edge[1], edge[0])
    except Exception:
        pass

    try:
        node_items = list(scene.graph.nodes_geometry)
    except Exception:
        node_items = []

    iterable = []
    if node_items:
        for node_name in node_items:
            try:
                T, geom_name = scene.graph[node_name]
                geom = scene.geometry.get(geom_name)
            except Exception:
                continue
            iterable.append((node_name, T, geom))
    else:
        for name, geom in scene.geometry.items():
            iterable.append((name, None, geom))

    groups = {}
    invalid_groups = set()
    for node_name, T, geom in iterable:
        if geom is None or not hasattr(geom, "vertices") or not hasattr(geom, "faces"):
            continue
        meta = getattr(geom, "metadata", None)
        is_gltf_prim = isinstance(meta, dict) and (meta.get("from_gltf_primitive") is True)
        if is_gltf_prim:
            parent = parent_of.get(node_name)
            comp_name = parent.strip() if (parent is not None and parent != base_frame) else node_name.strip()
        else:
            comp_name = node_name.strip()

        if not comp_name:
            continue

        verts = np.asarray(geom.vertices)
        faces = np.asarray(geom.faces)
        if len(faces) == 0:
            continue
        if (verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0
                or not np.issubdtype(verts.dtype, np.number) or not np.isfinite(verts).all()
                or faces.ndim != 2 or faces.shape[1] != 3
                or not np.issubdtype(faces.dtype, np.integer)
                or int(faces.min()) < 0 or int(faces.max()) >= len(verts)):
            invalid_groups.add(comp_name)
            continue
        if T is not None:
            T_arr = np.asarray(T)
            if not np.issubdtype(T_arr.dtype, np.number) or not np.isfinite(T_arr).all():
                invalid_groups.add(comp_name)
                continue

        mat = getattr(getattr(geom, "visual", None), "material", None)
        m = trimesh.Trimesh(vertices=verts.copy(), faces=faces.copy(), process=False)
        if T is not None:
            m.apply_transform(T)
        groups.setdefault(comp_name, []).append((m, mat))

    parts = []
    for comp_name, items in groups.items():
        if comp_name in invalid_groups or not items:
            continue
        meshes = [im[0] for im in items]
        merged = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        if not _valid_surface_mesh(merged, min_verts=min_verts):
            continue
        parts.append((comp_name, merged, [im[1] for im in items]))
    return parts


def _f1_at(matches, n_gen, n_gt, threshold):
    tp = sum(1 for (_i, _j, _s, iou) in matches if iou >= threshold)
    prec = tp / max(1, n_gen)
    rec = tp / max(1, n_gt)
    return round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--gen-blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    gt_dir = args.gt_dir
    with open(os.path.join(gt_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    uid = manifest["task_id"]

    manifest_parts = manifest.get("parts") or []
    seen_manifest_names = set()
    dup_manifest_names = set()
    for p in manifest_parts:
        nm = norm_name(p["name"])
        if nm in seen_manifest_names:
            dup_manifest_names.add(nm)
        seen_manifest_names.add(nm)
    if dup_manifest_names:
        _write_json(args.out, {
            "task_id": uid,
            "evaluation_protocol": EVALUATION_VERSION,
            "error": f"duplicate reference part names in manifest: {sorted(dup_manifest_names)}",
            "headline": None,
        })
        return

    owns_workdir = args.workdir is None
    workdir = args.workdir or tempfile.mkdtemp(prefix="partground_eval_")
    os.makedirs(workdir, exist_ok=True)
    try:
        gt_glb = os.path.join(workdir, "gt.glb")
        gen_glb = os.path.join(workdir, "gen.glb")
        if not export_glb(os.path.join(gt_dir, "gt.blend"), gt_glb, link_unlinked_collections=True):
            _write_json(args.out, {
                "task_id": uid,
                "evaluation_protocol": EVALUATION_VERSION,
                "error": "gt export failed",
                "headline": None,
            })
            return
        if not export_glb(args.gen_blend, gen_glb, link_unlinked_collections=False):
            _write_json(args.out, {
                "task_id": uid,
                "evaluation_protocol": EVALUATION_VERSION,
                "error": "gen export failed",
                "headline": None,
            })
            return

        gt_scene = trimesh.load(gt_glb, force="scene", process=False)
        gen_scene = trimesh.load(gen_glb, force="scene", process=False)
        gt_parts_raw = parts_of(gt_scene)
        gen_parts = parts_of(gen_scene)

        gt_name_set = seen_manifest_names
        gt_parts = [(n, m, mats) for n, m, mats in gt_parts_raw if norm_name(n) in gt_name_set]
        exported_gt_names = [norm_name(n) for n, _, _ in gt_parts]
        missing_ref = gt_name_set - set(exported_gt_names)
        if missing_ref or len(gt_parts) == 0:
            _write_json(args.out, {
                "task_id": uid,
                "evaluation_protocol": EVALUATION_VERSION,
                "error": f"incomplete reference geometry: missing {sorted(missing_ref)}",
                "headline": None,
            })
            return
        if len(exported_gt_names) != len(set(exported_gt_names)):
            dups = sorted({nm for nm in exported_gt_names if exported_gt_names.count(nm) > 1})
            _write_json(args.out, {
                "task_id": uid,
                "evaluation_protocol": EVALUATION_VERSION,
                "error": f"duplicate exported reference geometry: {dups}",
                "headline": None,
            })
            return

        gt_all = trimesh.util.concatenate([m for _, m, _ in gt_parts])
        diag = float(manifest["diag_m"])
        gen_blend_size, gen_blend_sha256 = _file_identity(args.gen_blend)
        materials_degraded = _is_materials_degraded(gt_glb) or _is_materials_degraded(gen_glb)

        resolved_run_id = args.run_id.strip() if (isinstance(args.run_id, str) and args.run_id.strip()) else None
        if resolved_run_id is None and args.gen_blend:
            sibling_log = os.path.join(os.path.dirname(os.path.abspath(args.gen_blend)), "run_log.json")
            if os.path.isfile(sibling_log):
                try:
                    with open(sibling_log, encoding="utf-8") as lf:
                        rl_data = json.load(lf)
                    if isinstance(rl_data, dict):
                        cand_id = rl_data.get("run_id")
                        art_sha = rl_data.get("artifact_sha256")
                        has_art_sha = isinstance(art_sha, str) and bool(art_sha)
                        if (isinstance(cand_id, str) and cand_id.strip()
                                and (not has_art_sha or art_sha == gen_blend_sha256)):
                            resolved_run_id = cand_id.strip()
                except (OSError, ValueError):
                    pass

        scores = {
            "task_id": uid,
            "n_gt_parts": len(gt_parts),
            "n_gen_parts": len(gen_parts),
            "evaluation_protocol": EVALUATION_VERSION,
            "alignment_protocol": ALIGNMENT_VERSION,
            "gen_blend_size": gen_blend_size,
            "gen_blend_sha256": gen_blend_sha256,
        }
        if resolved_run_id is not None:
            scores["run_id"] = resolved_run_id
        if materials_degraded:
            scores["materials_degraded"] = True

        bg = gt_all.bounds
        off_g = np.array([(bg[0][0] + bg[1][0]) / 2, bg[0][1], (bg[0][2] + bg[1][2]) / 2])
        scale_g = diag / max(1e-9, float(np.linalg.norm(bg[1] - bg[0])))
        scores["gt_scale_factor_applied"] = round(scale_g, 4)
        Tg = np.eye(4)
        Tg[:3, 3] = -off_g
        Sg = np.eye(4) * scale_g
        Sg[3, 3] = 1
        gt_parts = [(n, (lambda mm: (mm.apply_transform(Sg @ Tg), mm)[1])(m.copy()), mats)
                    for n, m, mats in gt_parts]
        gt_all = trimesh.util.concatenate([m for _, m, _ in gt_parts])

        if len(gen_parts) == 0:
            scores.update({"error": "no parts in gen", "L1": None, "L2": None, "headline": None})
            _write_json(args.out, scores)
            return

        gen_all = trimesh.util.concatenate([m for _, m, _ in gen_parts])
        b = gen_all.bounds
        offset = np.array([(b[0][0] + b[1][0]) / 2, b[0][1], (b[0][2] + b[1][2]) / 2])
        scale = diag / max(1e-9, float(np.linalg.norm(b[1] - b[0])))
        scores["scale_factor_applied"] = round(scale, 4)
        T = np.eye(4)
        T[:3, 3] = -offset
        S = np.eye(4) * scale
        S[3, 3] = 1
        gen_parts = [(n, (lambda mm: (mm.apply_transform(S @ T), mm)[1])(m.copy()), mats)
                     for n, m, mats in gen_parts]

        try:
            gen_parts, alignment = align_parts(gen_parts, gt_parts)
        except Exception as exc:
            scores.update({"error": f"whole-object alignment failed: {type(exc).__name__}: {exc}",
                           "headline": None})
            _write_json(args.out, scores)
            return
        alignment["prediction_normalization"] = (S @ T).tolist()
        alignment["reference_normalization"] = (Sg @ Tg).tolist()
        scores["alignment"] = alignment
        gen_all = trimesh.util.concatenate([m for _, m, _ in gen_parts])

        P = sample_points(gen_all, 8000)
        Q = sample_points(gt_all, 8000)
        taus = [diag * 0.01, diag * 0.02, diag * 0.05]
        cd, cd_p, cd_r = chamfer(P, Q)
        fs = fscore(P, Q, taus)
        scores["L1"] = {
            "chamfer": cd,
            "chamfer_gen2gt": cd_p,
            "chamfer_gt2gen": cd_r,
            "fscore": {str(t): v for t, v in fs.items()},
        }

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
            iou = voxel_iou(gen_parts[pi][1], gt_parts[gi][1], diag / 64)
            IOU[pi, gi] = iou
            matches.append((pi, gi, iou, iou))

        scores["naming"] = {
            "rate": round(len(matches) / max(1, len(gt_parts)), 4),
            "n_matched": len(matches),
            "unnamed_gen": [gen_parts[i][0] for i in extra_gen],
            "unmatched_gt": [gt_parts[j][0] for j in missing_gt],
        }

        per_part = []
        for (pi, gi, s, iou) in matches:
            gp = gen_parts[pi][1]
            tp = gt_parts[gi][1]
            Pp = sample_points(gp, 1500)
            Qp = sample_points(tp, 1500)
            fsp = fscore(Pp, Qp, taus)
            per_part.append({
                "gen": gen_parts[pi][0],
                "gt": gt_parts[gi][0],
                "iou": round(iou, 4),
                "score": round(s, 4),
                "f@2%": round(fsp[taus[1]]["f"], 4),
            })

        pen = penetration_stats([(n, m) for n, m, _ in gen_parts], pitch=diag / 64)
        pen_gt = penetration_stats([(n, m) for n, m, _ in gt_parts], pitch=diag / 64)
        eps = manifest.get("eps_contact", diag * 0.005)
        flt = floater_parts([(n, m) for n, m, _ in gen_parts], eps)
        scores["L2"] = {
            "part_f1@iou0.5": _f1_at(matches, len(gen_parts), len(gt_parts), 0.5),
            "part_f1@iou0.25": _f1_at(matches, len(gen_parts), len(gt_parts), 0.25),
            "matches": len(matches),
            "missing_gt": [gt_parts[j][0] for j in missing_gt],
            "extra_gen": [gen_parts[i][0] for i in extra_gen],
            "per_part": per_part,
            "diagnostics": {
                "penetration_pairs": len(pen),
                "penetration_pairs_gt": len(pen_gt),
                "penetration_delta": len(pen) - len(pen_gt),
                "penetration_max_depth": round(max((p.get("approx_depth", 0) for p in pen), default=0.0), 5),
                "floaters": flt,
            },
        }

        try:
            scores["headline"] = compute_headline(
                matches, missing_gt, extra_gen, gen_parts, gt_parts, manifest,
                diag, IOU, materials_degraded=materials_degraded)
        except Exception as e:
            import traceback
            traceback.print_exc()
            scores["headline"] = {"error": f"{type(e).__name__}: {e}"}

        contact = scores["headline"]
        scores["L2"]["diagnostics"].update({
            "contact_f1": contact.get("contact_f1@0.005D"),
            "contact_protocol": contact.get("contact_protocol"),
            "contact_threshold_fraction": 0.005,
            "contact_valid_for_auc": contact.get("contact_valid_for_auc"),
            "contact_n_gt_edges": contact.get("n_gt_edges"),
        })

        _write_json(args.out, scores)
        print("OK", args.out)
    finally:
        if owns_workdir:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
