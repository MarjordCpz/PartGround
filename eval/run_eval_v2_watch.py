#!/usr/bin/env python3
"""Incremental evaluation watcher and leaderboard aggregator for PartGround."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import glob
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from evaluation_protocol import EVALUATION_VERSION

HERE = _HERE
_DEFAULT_ROOT = os.path.dirname(HERE)
ROOT = _DEFAULT_ROOT
PY = sys.executable
REPORT_FILES = ()
RUNS_V = "runs"
GT_ROOT = None
TASK_IDS = None
REQUIRED_PROTOCOL = EVALUATION_VERSION
RESCORE = False
MANIFEST_DIR = None

METRICS = [
    "iou_global",
    "part_f1@iou0.10",
    "part_f1@iou0.25",
    "part_f1@iou0.5",
    "part_f1@iou0.75",
    "mPart_F1",
    "SQ",
    "RQ",
    "PQ",
    "B_material",
    "B_material_area",
    "delta_auc",
    "expen_mean",
    "contact_f_auc",
]

CATEGORY_ORDER = [
    "Furniture",
    "Vehicles",
    "Electronics & appliances",
    "Tools & equipment",
    "Architectural components",
    "Animals",
    "Household items",
    "Lighting",
    "Outdoor & landscape",
    "Weapons & military",
    "Humanoid characters",
    "Other",
]

_GROUP_TO_CATEGORY = {
    "家具": "Furniture",
    "载具": "Vehicles",
    "电子电器": "Electronics & appliances",
    "工具器械": "Tools & equipment",
    "建筑构件": "Architectural components",
    "动物生物": "Animals",
    "家居用品": "Household items",
    "灯具照明": "Lighting",
    "户外景观": "Outdoor & landscape",
    "武器军事": "Weapons & military",
    "人形角色": "Humanoid characters",
    "其他": "Other",
}

_CATEGORY_KEYWORDS = {
    "Vehicles": [
        "car", "luxury-supercar", "racing", "bicycle", "aircraft", "helicopter",
        "drone", "bus", "buggy", "cargo", "industrial-vehicle", "historic-vehicle",
        "hovercraft", "naval", "historic-watercraft", "fire-department", "motorcycle",
        "scooter", "train", "tram", "air-baloon", "spaceship", "boat", "truck",
        "van", "ambulance", "tractor",
    ],
    "Furniture": [
        "chair", "bar-chair", "bed", "bedroom", "bench", "bookcase", "cabinets",
        "commode", "desk", "furniture", "wardrobe", "table", "sofa", "stool",
        "nightstand", "dresser", "shelving", "office-chair", "kidsfurniture-bed",
        "kidsfurniture-chair", "kidsfurniture-wardrobe",
        "bathroomfurniture-furniture-set", "bathroomfurniture-faucet",
    ],
    "Electronics & appliances": [
        "computer", "laptop", "monitor", "keyboard", "mouse", "celullar-phone",
        "corded-phone", "tablet", "audio", "devices", "game-console",
        "communication", "household-appliances", "kitchen-appliance", "machine",
        "equipment", "camera", "photography", "tv", "projector", "printer", "server",
    ],
    "Animals": [
        "animal-nature", "mammal", "bird", "fish", "insect", "dinosaur", "reptile",
        "monster-creature", "nature", "microbiology", "internal-organ", "limbs",
        "skeleton", "skull",
    ],
    "Humanoid characters": [
        "character", "man", "woman", "child", "full-body", "head",
        "humanoids-military", "sci-fi-character", "fantasy", "figure", "rigged",
    ],
    "Architectural components": [
        "architecture", "building", "house", "facade-element", "door", "window",
        "stairs", "fence", "landmark", "cityspace", "exterior",
        "industrial-exterior", "construction", "3d-panel", "molding-carving",
        "column", "roof", "wall",
    ],
    "Lighting": [
        "lighting", "table-lamps", "floor-lamp", "ceiling-light", "ies-light",
        "industrial-light", "lamp", "lantern",
    ],
    "Household items": [
        "kitchen", "bathroom", "bathhub", "decoration", "curtain", "carpet",
        "floor-covering", "mirror", "clock", "vase", "bouquet", "plant", "pot",
        "tableware", "drink", "food", "food-drink", "container", "bag-case",
        "accessories", "clothing-accessories", "footwear", "headwear",
        "man-clothing", "bedding", "towel", "fitowall",
    ],
    "Tools & equipment": [
        "handtools", "tools", "instruments", "medical", "medicine", "exercise",
        "machine-tool",
    ],
    "Weapons & military": [
        "weapon", "military", "historic-military", "military-sci-fi", "historic",
        "historical", "sword", "gun", "rifle", "pistol", "armor",
    ],
    "Outdoor & landscape": [
        "landscape-nature", "nature-grass", "nature-indoor", "nature-outdoor",
        "fountain", "playground", "outdoor-furniture", "garden", "tree", "ground",
        "music", "piano", "guitar", "drum", "violin",
    ],
}

_VALID_TRACKS = ("A1", "A2")
_LEAF_MARKERS = ("run_log.json", "output.blend", "scores.json")

_THRESHOLD_FALLBACK_KEYS = {
    "part_f1@iou0.10": "0.1",
    "part_f1@iou0.25": "0.25",
    "part_f1@iou0.5": "0.5",
    "part_f1@iou0.75": "0.75",
}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _resolve_runs_root():
    if os.path.isabs(RUNS_V):
        return RUNS_V
    if os.path.abspath(ROOT) == os.path.abspath(_DEFAULT_ROOT) and os.path.exists(RUNS_V):
        return os.path.abspath(RUNS_V)
    cand = os.path.join(ROOT, RUNS_V)
    if not os.path.exists(cand) and os.path.exists(RUNS_V):
        return os.path.abspath(RUNS_V)
    return cand


def _resolve_gt_root():
    if GT_ROOT is None:
        return os.path.join(ROOT, "data", "gt")
    if os.path.isabs(GT_ROOT):
        return GT_ROOT
    if os.path.abspath(ROOT) == os.path.abspath(_DEFAULT_ROOT) and os.path.exists(GT_ROOT):
        return os.path.abspath(GT_ROOT)
    cand = os.path.join(ROOT, GT_ROOT)
    if not os.path.exists(cand) and os.path.exists(GT_ROOT):
        return os.path.abspath(GT_ROOT)
    return cand


def _blend_stat(blend_path):
    try:
        st = os.stat(blend_path)
        return [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return None


def _sha256_file(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_leaf_run_dir(path):
    return os.path.isdir(path) and any(
        os.path.isfile(os.path.join(path, marker)) for marker in _LEAF_MARKERS
    )


def _iter_run_dirs(runs_root):
    """Yield (run_dir, group_model, task_id, track) across 3-layer and 4-layer layouts."""
    if not os.path.isdir(runs_root):
        return []
    out = []
    leaf_3_dirs = set()
    for rd in sorted(glob.glob(os.path.join(runs_root, "*", "*", "*"))):
        if not _is_leaf_run_dir(rd):
            continue
        segs = os.path.relpath(rd, runs_root).split(os.sep)
        if len(segs) != 3 or segs[2] not in _VALID_TRACKS:
            continue
        if any(seg.startswith("workspace") for seg in segs):
            continue
        model, task_id, track = segs
        leaf_3_dirs.add(rd)
        out.append((rd, model, task_id, track))

    for rd in sorted(glob.glob(os.path.join(runs_root, "*", "*", "*", "*"))):
        if os.path.dirname(rd) in leaf_3_dirs or not _is_leaf_run_dir(rd):
            continue
        segs = os.path.relpath(rd, runs_root).split(os.sep)
        if len(segs) != 4 or segs[3] not in _VALID_TRACKS:
            continue
        if any(seg.startswith("workspace") for seg in segs):
            continue
        model, condition, task_id, track = segs
        out.append((rd, f"{model}/{condition}", task_id, track))

    out.sort(key=lambda item: item[0])
    return out


def _nonempty_id(value):
    return (isinstance(value, str) and bool(value.strip())) or (
        value is not None and not isinstance(value, (str, bool))
    )


def _run_log_matches_blend(rd, run_log_dict):
    if not isinstance(run_log_dict, dict):
        return True
    l_sha = run_log_dict.get("artifact_sha256")
    if isinstance(l_sha, str) and l_sha:
        blend_path = os.path.join(rd, "output.blend")
        if not os.path.isfile(blend_path) or _sha256_file(blend_path) != l_sha:
            return False
    return True


def _score_matches_current_artifact(rd, score_dict, run_log_dict=None):
    if not isinstance(score_dict, dict) or score_dict.get("error"):
        return False
    h = score_dict.get("headline")
    if not isinstance(h, dict) or h.get("error"):
        return False

    s_run_id = score_dict.get("run_id")
    l_run_id = run_log_dict.get("run_id") if isinstance(run_log_dict, dict) else None
    if _nonempty_id(l_run_id):
        if s_run_id != l_run_id:
            return False
    elif _nonempty_id(s_run_id):
        return False

    s_sha = score_dict.get("gen_blend_sha256")
    l_sha = run_log_dict.get("artifact_sha256") if isinstance(run_log_dict, dict) else None
    has_s_sha = isinstance(s_sha, str) and bool(s_sha)
    has_l_sha = isinstance(l_sha, str) and bool(l_sha)
    if has_l_sha and s_sha != l_sha:
        return False
    if has_s_sha and has_l_sha and s_sha != l_sha:
        return False

    expected_sha = l_sha if has_l_sha else (s_sha if has_s_sha else None)
    if expected_sha is not None:
        blend_path = os.path.join(rd, "output.blend")
        if os.path.isfile(blend_path) and _sha256_file(blend_path) != expected_sha:
            return False
    return True


def _extract_headline_row(score):
    h = dict(score.get("headline") or {})
    by_thr = h.get("part_f1_by_threshold")
    if isinstance(by_thr, dict):
        for key, thr_key in _THRESHOLD_FALLBACK_KEYS.items():
            if not finite(h.get(key)):
                entry = by_thr.get(thr_key)
                if isinstance(entry, dict) and finite(entry.get("f1")):
                    h[key] = entry["f1"]
    if not finite(h.get("mPart_F1")):
        four = [h.get(key) for key in _THRESHOLD_FALLBACK_KEYS]
        if all(finite(v) for v in four):
            h["mPart_F1"] = round(sum(four) / 4.0, 4)
    h["chamfer"] = (score.get("L1") or {}).get("chamfer")
    h["naming_rate"] = (score.get("naming") or {}).get("rate")
    return h


def summarize_scores(scores):
    """Aggregate finite task scores and record per-metric valid denominators."""
    rows = []
    protocols = set()
    for score in scores:
        h = score.get("headline")
        if score.get("error") or not isinstance(h, dict) or h.get("error"):
            continue
        protocols.add(score.get("evaluation_protocol", "unversioned"))
        rows.append(_extract_headline_row(score))
    if len(protocols) > 1:
        raise ValueError("Do not pool different evaluator protocols: " + ", ".join(sorted(protocols)))

    result = {"n_scored": len(rows), "n_valid": {}, "aggregation": {},
              "evaluation_protocols": sorted(protocols)}
    for metric in METRICS + ["chamfer", "naming_rate", "B_material_coverage"]:
        values = [r[metric] for r in rows if finite(r.get(metric))]
        reducer = statistics.median if metric == "chamfer" else statistics.mean
        result[metric] = round(reducer(values), 4) if values else None
        result["n_valid"][metric] = len(values)
        result["aggregation"][metric] = "median" if metric == "chamfer" else "mean"
    counted = [r for r in rows if finite(r.get("B_material_n_scored")) and finite(r.get("n_matches"))]
    result["material_pairs"] = {
        "n_tasks_with_counts": len(counted),
        "n_valid_pairs": sum(r["B_material_n_scored"] for r in counted) if counted else None,
        "n_matched_pairs": sum(r["n_matches"] for r in counted) if counted else None,
    }
    return result


def _category_from_manifest(manifest):
    canon_lower = {c.lower(): c for c in CATEGORY_ORDER}
    grp = manifest.get("group")
    if isinstance(grp, str) and grp.strip():
        g = grp.strip()
        if g in _GROUP_TO_CATEGORY:
            return _GROUP_TO_CATEGORY[g]
        if g.lower() in canon_lower:
            return canon_lower[g.lower()]
    cat = (manifest.get("cat") or "").strip().lower()
    if cat in canon_lower:
        return canon_lower[cat]
    for eng_cat, kws in _CATEGORY_KEYWORDS.items():
        if cat in kws:
            return eng_cat
        for kw in kws:
            if kw in cat or (cat and cat in kw):
                return eng_cat
    return "Other"


def load_manifest_index(manifest_dir):
    """Load {task_id: {"category": str, "n_parts": int}} from a directory or tar.gz archive."""
    if not manifest_dir or not os.path.exists(manifest_dir):
        raise ValueError(f"Manifest path does not exist: {manifest_dir}")
    index = {}

    def _ingest(data, fallback_tid=None):
        if not isinstance(data, dict) or "parts" not in data:
            return
        tid = data.get("task_id") or fallback_tid
        if not tid:
            return
        index[tid] = {
            "category": _category_from_manifest(data),
            "n_parts": len(data.get("parts") or []),
        }

    def _ingest_tar(tar_path):
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".json"):
                    base = os.path.basename(member.name)[:-5]
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        _ingest(json.loads(fobj.read().decode("utf-8")), fallback_tid=base)

    if os.path.isfile(manifest_dir) and manifest_dir.endswith((".tar.gz", ".tgz", ".tar")):
        _ingest_tar(manifest_dir)
    elif os.path.isdir(manifest_dir):
        archive = os.path.join(manifest_dir, "gt_manifest.tar.gz")
        if os.path.isfile(archive):
            _ingest_tar(archive)
        sub_dir = os.path.join(manifest_dir, "gt_manifest")
        search_dirs = [manifest_dir] + ([sub_dir] if os.path.isdir(sub_dir) else [])
        for sdir in search_dirs:
            for entry in sorted(os.listdir(sdir)):
                full = os.path.join(sdir, entry)
                if os.path.isfile(full) and entry.endswith(".json") and entry != "leaderboard.json":
                    with open(full, encoding="utf-8") as f:
                        _ingest(json.load(f), fallback_tid=entry[:-5])
                elif os.path.isdir(full):
                    mf = os.path.join(full, "manifest.json")
                    if os.path.isfile(mf):
                        with open(mf, encoding="utf-8") as f:
                            _ingest(json.load(f), fallback_tid=entry)

    if not index:
        raise ValueError(f"No valid manifest files found in: {manifest_dir}")
    return index


def has_gt(task_id):
    if TASK_IDS is not None and task_id not in TASK_IDS:
        return False
    d = os.path.join(_resolve_gt_root(), task_id)
    return (os.path.exists(os.path.join(d, "manifest.json"))
            and os.path.exists(os.path.join(d, "gt.blend")))


def _record_eval_error(rd, blend_path, status):
    bstat = _blend_stat(blend_path)
    if bstat is None:
        return
    err_path = os.path.join(rd, "eval_error.json")
    try:
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump({
                "blend_stat": bstat,
                "evaluation_protocol": EVALUATION_VERSION,
                "error": status,
            }, f, ensure_ascii=False)
    except OSError:
        pass


def eval_one(rd):
    scores_path = os.path.join(rd, "scores.json")
    err_path = os.path.join(rd, "eval_error.json")
    blend_path = os.path.join(rd, "output.blend")
    rl_path = os.path.join(rd, "run_log.json")
    task_id = os.path.basename(os.path.dirname(os.path.abspath(rd)))
    gt = os.path.join(_resolve_gt_root(), task_id)

    run_id = None
    run_log = None
    if os.path.isfile(rl_path):
        try:
            with open(rl_path, encoding="utf-8") as f:
                run_log = json.load(f)
            if isinstance(run_log, dict) and _nonempty_id(run_log.get("run_id")):
                run_id = run_log["run_id"]
        except (OSError, ValueError):
            run_log = None

    if not _run_log_matches_blend(rd, run_log):
        status = "fail:run_log artifact_sha256 does not match output.blend"
        _record_eval_error(rd, blend_path, status)
        return rd, status

    workdir = tempfile.mkdtemp(prefix="partground_eval_watch_")
    pending_path = os.path.join(workdir, "scores.json")
    try:
        p = subprocess.run([PY, os.path.join(HERE, "run_eval.py"),
                            "--gt-dir", gt,
                            "--gen-blend", blend_path,
                            "--out", pending_path, "--workdir", workdir],
                           timeout=1200, capture_output=True, text=True)
        if os.path.exists(pending_path):
            with open(pending_path, encoding="utf-8") as f:
                result = json.load(f)
            if not isinstance(result, dict):
                status = "fail:invalid evaluator output (expected object)"
                _record_eval_error(rd, blend_path, status)
                return rd, status
            headline = result.get("headline")
            if (p.returncode == 0 and not result.get("error")
                    and isinstance(headline, dict) and not headline.get("error")
                    and result.get("evaluation_protocol") == EVALUATION_VERSION):
                blend_sha = result.get("gen_blend_sha256") or _sha256_file(blend_path)
                if blend_sha is not None:
                    result["gen_blend_sha256"] = blend_sha
                if run_id is not None:
                    result["run_id"] = run_id

                if os.path.exists(scores_path):
                    with open(scores_path, "rb") as f:
                        digest = hashlib.sha256(f.read()).hexdigest()[:12]
                    backup = os.path.join(rd, f"scores.previous-{digest}.json")
                    if not os.path.exists(backup):
                        shutil.copy2(scores_path, backup)

                replacement = scores_path + ".tmp"
                with open(replacement, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)
                os.replace(replacement, scores_path)
                try:
                    os.remove(err_path)
                except FileNotFoundError:
                    pass
                return rd, "ok"
            error = result.get("error") or (headline.get("error") if isinstance(headline, dict) else None)
            status = "fail:" + str(error or "invalid evaluator output")[:200]
            _record_eval_error(rd, blend_path, status)
            return rd, status
        status = "fail:" + (p.stdout + p.stderr)[-200:]
        _record_eval_error(rd, blend_path, status)
        return rd, status
    except subprocess.TimeoutExpired:
        _record_eval_error(rd, blend_path, "timeout")
        return rd, "timeout"
    except (OSError, ValueError) as error:
        status = "fail:" + str(error)[:200]
        _record_eval_error(rd, blend_path, status)
        return rd, status
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def scan_todo():
    todo = []
    runs_root = _resolve_runs_root()
    for rd, _group_model, task_id, _track in _iter_run_dirs(runs_root):
        blend_path = os.path.join(rd, "output.blend")
        if not os.path.isfile(blend_path):
            continue
        rl_path = os.path.join(rd, "run_log.json")
        try:
            with open(rl_path, encoding="utf-8") as f:
                run_log = json.load(f)
            if not isinstance(run_log, dict) or run_log.get("success") is not True:
                continue
        except Exception:
            continue

        if not _run_log_matches_blend(rd, run_log):
            continue

        err_path = os.path.join(rd, "eval_error.json")
        if not RESCORE and os.path.isfile(err_path):
            try:
                with open(err_path, encoding="utf-8") as f:
                    err_rec = json.load(f)
                if (isinstance(err_rec, dict)
                        and err_rec.get("evaluation_protocol") == REQUIRED_PROTOCOL
                        and err_rec.get("blend_stat") == _blend_stat(blend_path)):
                    continue
            except Exception:
                pass

        score_path = os.path.join(rd, "scores.json")
        if os.path.isfile(score_path):
            try:
                with open(score_path, encoding="utf-8") as f:
                    score_rec = json.load(f)
            except Exception:
                score_rec = None
            if isinstance(score_rec, dict):
                proto = score_rec.get("evaluation_protocol", "unversioned")
                if proto == REQUIRED_PROTOCOL:
                    if _score_matches_current_artifact(rd, score_rec, run_log):
                        continue
                elif not RESCORE:
                    continue

        if has_gt(task_id):
            todo.append(rd)
    return todo


def aggregate(n_tasks, manifest_index=None):
    groups = {}
    runs_root = _resolve_runs_root()
    for rd, group_model, task_id, track in _iter_run_dirs(runs_root):
        if TASK_IDS is not None and task_id not in TASK_IDS:
            continue
        rl_path = os.path.join(rd, "run_log.json")
        score_path = os.path.join(rd, "scores.json")

        run_log = None
        if os.path.isfile(rl_path):
            g = groups.setdefault(
                (group_model, track),
                {"n_success": 0, "n_scorable": 0, "wall": [], "n_excluded_protocol": 0, "scores": []},
            )
            try:
                with open(rl_path, encoding="utf-8") as f:
                    run_log = json.load(f)
            except Exception:
                run_log = None
            if isinstance(run_log, dict) and run_log.get("success") is True:
                g["n_success"] += 1
                wall_s = run_log.get("wall_s")
                if finite(wall_s) and wall_s >= 0:
                    g["wall"].append(wall_s)
                if has_gt(task_id):
                    g["n_scorable"] += 1

        if os.path.isfile(score_path):
            g = groups.setdefault(
                (group_model, track),
                {"n_success": 0, "n_scorable": 0, "wall": [], "n_excluded_protocol": 0, "scores": []},
            )
            try:
                with open(score_path, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception:
                continue
            if not isinstance(d, dict) or d.get("error") or not isinstance(d.get("headline"), dict) or d["headline"].get("error"):
                continue
            if not isinstance(run_log, dict) or run_log.get("success") is not True:
                continue
            if d.get("evaluation_protocol", "unversioned") != REQUIRED_PROTOCOL:
                g["n_excluded_protocol"] += 1
                continue
            if not _score_matches_current_artifact(rd, d, run_log):
                g["n_excluded_protocol"] += 1
                continue
            score_copy = dict(d)
            score_copy.setdefault("task_id", task_id)
            g["scores"].append(score_copy)

    ref_cat_parts = None
    if manifest_index:
        ref_cat_parts = {c: [] for c in CATEGORY_ORDER}
        for meta in manifest_index.values():
            if finite(meta.get("n_parts")):
                ref_cat_parts.setdefault(meta["category"], []).append(meta["n_parts"])

    rows = []
    for (group_model, track), g in sorted(groups.items()):
        sc = g.get("scores", [])
        wall = sorted(g["wall"])
        rec = {
            "model": group_model,
            "track": track,
            "n_tasks": n_tasks,
            "n_success": g["n_success"],
            "exec_rate": round(g["n_success"] / max(1, n_tasks), 4),
            "n_scorable": g["n_scorable"],
            "n_scored": len(sc),
            "n_excluded_protocol": g["n_excluded_protocol"],
            "required_evaluation_protocol": REQUIRED_PROTOCOL,
            "n_wall_valid": len(wall),
            "wall_mean_s": round(statistics.mean(wall), 1) if wall else None,
            "wall_median_s": round(statistics.median(wall), 1) if wall else None,
        }
        rec.update(summarize_scores(sc))
        if manifest_index:
            cat_buckets = {c: [] for c in CATEGORY_ORDER}
            eval_cat_parts = {c: [] for c in CATEGORY_ORDER}
            for item in sc:
                tid = item.get("task_id")
                meta = manifest_index.get(tid)
                cat_name = meta["category"] if meta else "Other"
                cat_buckets.setdefault(cat_name, []).append(item)
                pcount = meta.get("n_parts") if meta else item.get("n_gt_parts")
                if finite(pcount):
                    eval_cat_parts.setdefault(cat_name, []).append(pcount)
            by_cat = {}
            for cat_name in CATEGORY_ORDER:
                cat_sc = cat_buckets.get(cat_name, [])
                summary = summarize_scores(cat_sc)
                ref_p = ref_cat_parts.get(cat_name, []) if ref_cat_parts else []
                eval_p = eval_cat_parts.get(cat_name, [])
                by_cat[cat_name] = {
                    "n_scored": summary["n_scored"],
                    "ref_mean_parts": round(statistics.mean(ref_p), 1) if ref_p else None,
                    "eval_mean_parts": round(statistics.mean(eval_p), 1) if eval_p else None,
                    "iou_global": summary["iou_global"],
                    "part_f1@iou0.5": summary["part_f1@iou0.5"],
                    "B_material": summary["B_material"],
                    "delta_auc": summary["delta_auc"],
                }
            rec["by_category"] = by_cat
        rows.append(rec)
    return rows


def write_board(rows):
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    runs_root = _resolve_runs_root()
    os.makedirs(runs_root, exist_ok=True)
    board = {"updated_at": ts, "evaluation_protocol": REQUIRED_PROTOCOL,
             "metrics": METRICS + ["chamfer"], "groups": rows}
    path = os.path.join(runs_root, "leaderboard.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) else "—"

    lines = [
        "# PartGround Leaderboard",
        "",
        f"Updated at {ts}",
        "",
        f"Protocol: `{REQUIRED_PROTOCOL}`. Excluded score files (`excluded_protocol_mismatch`): {sum(r['n_excluded_protocol'] for r in rows)}.",
        "Aggregation: median for Chamfer distance (`CD`), arithmetic mean for all other metrics over valid scored tasks.",
        "Directions: lower is better (`↓`) for `CD` and `ExPen`; higher is better (`↑`) for all other metrics.",
        "",
        "| Model | Setting | Exec↑ | Scored↑ | Name↑ | IoU↑ | CD↓ | SQ↑ | F1@.5↑ | mF1↑ | RQ↑ | PQ↑ | Mat.↑ | ΔAUC↑ | ExPen↓ | ContactF↑ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            "| {model} | {track} | {ns}/{nt} | {nsc}/{nbl} | {nm} | {iou} | {cd} | {sq} | {f1} | {mf1} | {rq} | {pq} | {bm} | {da} | {ep} | {cf} |".format(
                model=r["model"], track=r["track"], ns=r["n_success"], nt=r["n_tasks"],
                nsc=r["n_scored"], nbl=r["n_scorable"], nm=fmt(r.get("naming_rate")),
                iou=fmt(r["iou_global"]), cd=fmt(r.get("chamfer")),
                sq=fmt(r["SQ"]), f1=fmt(r["part_f1@iou0.5"]),
                mf1=fmt(r.get("mPart_F1")), rq=fmt(r["RQ"]), pq=fmt(r["PQ"]),
                bm=fmt(r["B_material"]), da=fmt(r["delta_auc"]),
                ep=fmt(r["expen_mean"]), cf=fmt(r["contact_f_auc"])))

    if any("by_category" in r for r in rows):
        lines.extend([
            "",
            "## Category Breakdown (IoU / Part-F1 / Mat. / ΔAUC)",
            "",
            "| Category | Model | Setting | Scored | RefParts | EvalParts | IoU↑ | F1@.5↑ | Mat.↑ | ΔAUC↑ |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ])
        for cat_name in CATEGORY_ORDER:
            for r in rows:
                c = (r.get("by_category") or {}).get(cat_name)
                if not c or c["n_scored"] == 0:
                    continue
                rp = f"{c['ref_mean_parts']:.1f}" if isinstance(c.get("ref_mean_parts"), (int, float)) else "—"
                ep = f"{c['eval_mean_parts']:.1f}" if isinstance(c.get("eval_mean_parts"), (int, float)) else "—"
                lines.append(
                    f"| {cat_name} | {r['model']} | {r['track']} | {c['n_scored']} | {rp} | {ep} "
                    f"| {fmt(c['iou_global'])} | {fmt(c['part_f1@iou0.5'])} "
                    f"| {fmt(c['B_material'])} | {fmt(c['delta_auc'])} |"
                )

    md_path = os.path.join(runs_root, "LEADERBOARD.md")
    tmp = md_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, md_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--ids", default=None, help="Task ID file (one ID per line)")
    ap.add_argument("--gt-root", default=None, help="Directory containing reference task folders")
    ap.add_argument("--manifest-dir", default=None,
                    help="Optional manifest directory or archive for 12-category breakdown")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Aggregate existing score files without invoking Blender")
    ap.add_argument("--rescore", dest="rescore", action="store_true",
                    help="Re-score existing scenes under the current evaluator protocol")
    ap.add_argument("--evaluation-protocol", default=EVALUATION_VERSION,
                    help="Evaluator protocol version to aggregate")
    ap.add_argument("--runs-root", default="runs",
                    help="Root directory containing model run outputs")
    ap.add_argument("--report", default=None,
                    help="Comma-separated completion marker files")
    args = ap.parse_args()
    global RUNS_V, GT_ROOT, REPORT_FILES, TASK_IDS, REQUIRED_PROTOCOL, RESCORE, MANIFEST_DIR
    if args.evaluation_protocol != EVALUATION_VERSION and not args.aggregate_only:
        ap.error("Non-current protocols can only be read with --aggregate-only")
    if args.aggregate_only and args.rescore:
        ap.error("--aggregate-only cannot be combined with --rescore")
    REQUIRED_PROTOCOL = args.evaluation_protocol
    RESCORE = args.rescore
    RUNS_V = args.runs_root
    GT_ROOT = args.gt_root
    MANIFEST_DIR = args.manifest_dir
    REPORT_FILES = tuple(x for x in (args.report or "").split(",") if x)

    ids_path = args.ids
    if ids_path is None:
        default_ids = os.path.join(ROOT, "benchmark_data", "task_ids.txt")
        if os.path.isfile(default_ids):
            ids_path = default_ids

    if ids_path is not None:
        with open(ids_path, encoding="utf-8") as f:
            TASK_IDS = {
                s for s in (line.strip() for line in f)
                if s and not s.startswith("#")
            }
        if not TASK_IDS:
            ap.error("Task ID list is empty")
        n_tasks = len(TASK_IDS)
    else:
        TASK_IDS = None
        discovered = {t for _, _, t, _ in _iter_run_dirs(_resolve_runs_root())}
        n_tasks = max(1, len(discovered))

    try:
        manifest_index = load_manifest_index(MANIFEST_DIR) if MANIFEST_DIR else None
    except (ValueError, OSError) as exc:
        ap.error(str(exc))

    if args.aggregate_only:
        write_board(aggregate(n_tasks, manifest_index=manifest_index))
        return
    print(f"Tasks={n_tasks}; workers={args.workers}; interval={args.interval}s", flush=True)
    while True:
        todo = scan_todo()
        if todo:
            print(f"[{time.strftime('%H:%M:%S')}] Pending evaluations: {len(todo)}", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(eval_one, rd): rd for rd in todo}
                for fut in as_completed(futs):
                    rd, s = fut.result()
                    rel = os.path.relpath(rd, _resolve_runs_root())
                    print(f"  {s:12s} {rel}", flush=True)
                    write_board(aggregate(n_tasks, manifest_index=manifest_index))
        else:
            write_board(aggregate(n_tasks, manifest_index=manifest_index))
        if args.once:
            break
        if not todo and REPORT_FILES and all(os.path.exists(f) for f in REPORT_FILES):
            print("Run reports complete and evaluation queue empty; exiting.", flush=True)
            write_board(aggregate(n_tasks, manifest_index=manifest_index))
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
