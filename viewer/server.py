#!/usr/bin/env python3
"""PartGround Benchmark Viewer — zero-dependency standard-library HTTP server.

Usage:
  python3 viewer/server.py [--root <project_root>] [--runs-root runs] [--evaluation-protocol partground-eval-v1] [--host 127.0.0.1] [--port 8902]

Routes:
  /                 Single-page evaluation viewer (static/index.html)
  /api/jobs         All valid scored runs matching the active evaluation protocol
  /api/job          Detailed scores, run log, reference views, and labeled part views
  /api/overview     Metric distributions and per-configuration aggregations
  /api/leaderboard  Configuration leaderboard (median Chamfer distance; mean for other metrics)
  /api/prompt       Live prompt preview rendered through harness/agent_runner.py and protocol.py
  /img, /glb, /file Project-scoped static media and scene files
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import mimetypes
import os
from socketserver import ThreadingMixIn
import statistics
import sys
from urllib.parse import parse_qs, unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
RUNS_ROOT = "runs"

HARNESS_DIR = os.path.join(ROOT, "harness")
EVAL_DIR = os.path.join(ROOT, "eval")
for _mod_dir in (HARNESS_DIR, EVAL_DIR):
    if os.path.isdir(_mod_dir) and _mod_dir not in sys.path:
        sys.path.insert(0, _mod_dir)

import agent_runner  # noqa: E402
from evaluation_protocol import EVALUATION_VERSION  # noqa: E402
import inputs as harness_inputs  # noqa: E402
import protocol  # noqa: E402

REQUIRED_PROTOCOL = EVALUATION_VERSION
UNSAFE_INLINE_MIMES = frozenset({
    "text/html",
    "application/xhtml+xml",
    "image/svg+xml",
    "text/xml",
    "application/xml",
    "text/javascript",
    "application/javascript",
    "application/x-javascript",
})

HEADLINE_METRICS = [
    "iou_global",
    "SQ",
    "part_f1@iou0.10",
    "part_f1@iou0.25",
    "part_f1@iou0.5",
    "part_f1@iou0.75",
    "mPart_F1",
    "RQ",
    "PQ",
    "B_material",
    "B_material_area",
    "B_material_coverage",
    "delta_auc",
    "expen_mean",
    "contact_f_auc",
]
AGGREGATED_METRICS = [
    "iou_global",
    "chamfer",
    "SQ",
    "part_f1@iou0.10",
    "part_f1@iou0.25",
    "part_f1@iou0.5",
    "part_f1@iou0.75",
    "mPart_F1",
    "RQ",
    "PQ",
    "B_material",
    "B_material_area",
    "B_material_coverage",
    "delta_auc",
    "expen_mean",
    "contact_f_auc",
    "naming_rate",
]
_THRESHOLD_FALLBACK_KEYS = {
    "part_f1@iou0.10": "0.1",
    "part_f1@iou0.25": "0.25",
    "part_f1@iou0.5": "0.5",
    "part_f1@iou0.75": "0.75",
}


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_path(rel, root=None):
    """Resolve an existing path within its allowed root, rejecting traversal and external symlinks."""
    if not isinstance(rel, str) or not rel or "\0" in rel:
        return None
    base = os.path.realpath(ROOT if root is None else root)
    try:
        resolved = os.path.realpath(os.path.join(base, rel))
        if os.path.commonpath((base, resolved)) != base:
            return None
        return resolved if os.path.exists(resolved) else None
    except (OSError, ValueError):
        return None


def valid_component(value):
    return (
        isinstance(value, str)
        and bool(value)
        and value not in (".", "..")
        and not any(c in value for c in ("/", "\\", "\0"))
    )


def _rel_to_root(abs_path):
    base = os.path.realpath(ROOT)
    return os.path.relpath(abs_path, base).replace(os.sep, "/")


def _clean_json(obj):
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _is_sensitive_segments(parts):
    if not parts:
        return True
    if len(parts) >= 2 and parts[0].lower() == "data" and parts[1].lower() == "gt":
        return True
    for seg in parts:
        low = seg.lower()
        if seg.startswith(".") or low.startswith("workspace") or low.endswith("_home"):
            return True
    leaf = parts[-1].lower()
    if "credentials" in leaf or "auth" in leaf or leaf.endswith((".pem", ".key")):
        return True
    return False


def task_metadata_map():
    """Load optional task display metadata from data/taskset.json or per-task meta.json."""
    out = {}
    ts_path = safe_path(os.path.join("data", "taskset.json"))
    if ts_path and os.path.isfile(ts_path):
        try:
            with open(ts_path, encoding="utf-8") as f:
                for t in json.load(f).get("tasks", []):
                    if isinstance(t, dict) and isinstance(t.get("id"), str):
                        out[t["id"]] = {
                            "name": t.get("name"),
                            "cat": t.get("cat"),
                            "tier": t.get("tier"),
                            "group": t.get("group"),
                        }
        except Exception:
            pass
    tasks_dir = safe_path(os.path.join("data", "tasks"))
    if tasks_dir and os.path.isdir(tasks_dir):
        for tid in sorted(os.listdir(tasks_dir)):
            if not valid_component(tid) or tid in out:
                continue
            mp = safe_path(os.path.join("data", "tasks", tid, "meta.json"))
            if not mp or not os.path.isfile(mp):
                continue
            try:
                with open(mp, encoding="utf-8") as f:
                    m = json.load(f)
                if isinstance(m, dict):
                    out[tid] = {
                        "name": m.get("name"),
                        "cat": m.get("cat"),
                        "tier": m.get("tier"),
                        "group": m.get("group"),
                    }
            except Exception:
                continue
    return out


def _iter_run_dirs():
    """Yield (model, condition, task, track, abs_run_dir) across 3-level and 4-level layouts."""
    runs_base = safe_path(RUNS_ROOT)
    if not runs_base or not os.path.isdir(runs_base):
        return
    try:
        models = sorted(os.listdir(runs_base))
    except OSError:
        return
    for model in models:
        if not valid_component(model) or model.startswith("workspace"):
            continue
        d1 = safe_path(os.path.join(RUNS_ROOT, model))
        if not d1 or not os.path.isdir(d1):
            continue
        try:
            lvl2_entries = sorted(os.listdir(d1))
        except OSError:
            continue
        for lvl2 in lvl2_entries:
            if not valid_component(lvl2) or lvl2 in ("A1", "A2") or lvl2.startswith("workspace"):
                continue
            d2 = safe_path(os.path.join(RUNS_ROOT, model, lvl2))
            if not d2 or not os.path.isdir(d2):
                continue
            try:
                lvl3_entries = sorted(os.listdir(d2))
            except OSError:
                continue
            for lvl3 in lvl3_entries:
                if not valid_component(lvl3) or lvl3.startswith("workspace"):
                    continue
                d3 = safe_path(os.path.join(RUNS_ROOT, model, lvl2, lvl3))
                if not d3 or not os.path.isdir(d3):
                    continue
                if lvl3 in ("A1", "A2"):
                    if (safe_path(os.path.join(d3, "scores.json"))
                            or safe_path(os.path.join(d3, "run_log.json"))
                            or safe_path(os.path.join(d3, "output.blend"))):
                        yield model, "", lvl2, lvl3, d3
                    continue
                try:
                    lvl4_entries = sorted(os.listdir(d3))
                except OSError:
                    continue
                for lvl4 in lvl4_entries:
                    if lvl4 not in ("A1", "A2"):
                        continue
                    d4 = safe_path(os.path.join(RUNS_ROOT, model, lvl2, lvl3, lvl4))
                    if not d4 or not os.path.isdir(d4):
                        continue
                    if (safe_path(os.path.join(d4, "scores.json"))
                            or safe_path(os.path.join(d4, "run_log.json"))
                            or safe_path(os.path.join(d4, "output.blend"))):
                        yield model, lvl2, lvl3, lvl4, d4


def _nonempty_id(value):
    return (isinstance(value, str) and bool(value.strip())) or (
        value is not None and not isinstance(value, (str, bool))
    )


def _score_matches_run(rd, scores, run_log):
    """Verify bidirectional run_id and scene SHA-256 consistency across scores, run_log, and output.blend."""
    s_run = scores.get("run_id")
    l_run = run_log.get("run_id")
    if _nonempty_id(l_run):
        if s_run != l_run:
            return False
    elif _nonempty_id(s_run):
        return False

    s_sha = scores.get("gen_blend_sha256") or scores.get("artifact_sha256")
    l_sha = run_log.get("artifact_sha256")
    has_l_sha = isinstance(l_sha, str) and bool(l_sha.strip())
    has_s_sha = isinstance(s_sha, str) and bool(s_sha.strip())
    if has_l_sha:
        if not has_s_sha or s_sha != l_sha:
            return False
    if has_l_sha or has_s_sha:
        expected_sha = l_sha if has_l_sha else s_sha
        blend_fp = safe_path(os.path.join(rd, "output.blend"))
        if blend_fp and os.path.isfile(blend_fp):
            try:
                if _sha256_file(blend_fp) != expected_sha:
                    return False
            except OSError:
                return False
    return True


def _extract_headline_metrics(headline):
    h = dict(headline)
    by_thr = h.get("part_f1_by_threshold")
    if isinstance(by_thr, dict):
        for key, thr_key in _THRESHOLD_FALLBACK_KEYS.items():
            if not _finite(h.get(key)):
                entry = by_thr.get(thr_key)
                if isinstance(entry, dict) and _finite(entry.get("f1")):
                    h[key] = entry["f1"]
    if not _finite(h.get("mPart_F1")):
        thr_vals = [h.get(k) for k in ("part_f1@iou0.10", "part_f1@iou0.25", "part_f1@iou0.5", "part_f1@iou0.75")]
        if all(_finite(v) for v in thr_vals):
            h["mPart_F1"] = round(sum(thr_vals) / 4.0, 4)
    return {m: h.get(m) for m in HEADLINE_METRICS}


def scan_jobs(required_protocol=None):
    """Return scored runs matching required_protocol, succeeded run_log, and artifact provenance."""
    req_proto = REQUIRED_PROTOCOL if required_protocol is None else required_protocol
    names = task_metadata_map()
    jobs = []
    for model, cond, task, track, rd in _iter_run_dirs():
        if track not in ("A1", "A2"):
            continue
        rl_path = safe_path(os.path.join(rd, "run_log.json"))
        sc_path = safe_path(os.path.join(rd, "scores.json"))
        if not rl_path or not os.path.isfile(rl_path) or not sc_path or not os.path.isfile(sc_path):
            continue
        try:
            with open(rl_path, encoding="utf-8") as rf:
                run_log = json.load(rf)
            with open(sc_path, encoding="utf-8") as sf:
                scores = json.load(sf)
        except Exception:
            continue
        if not isinstance(run_log, dict) or run_log.get("success") is not True:
            continue
        if not isinstance(scores, dict) or scores.get("error"):
            continue
        if scores.get("evaluation_protocol") != req_proto:
            continue
        h = scores.get("headline")
        if not isinstance(h, dict) or h.get("error"):
            continue
        if not _score_matches_run(rd, scores, run_log):
            continue

        info = names.get(task) or {}
        group_id = f"{model}/{cond}" if cond else model
        wall_s = run_log.get("wall_s")
        if wall_s is None:
            wall_s = run_log.get("total_s")
        rec = {
            "model": model,
            "condition": cond,
            "group_id": group_id,
            "task": task,
            "track": track,
            "run_rel": _rel_to_root(rd),
            "evaluation_protocol": scores.get("evaluation_protocol"),
            "success": True,
            "wall_s": wall_s if _finite(wall_s) else None,
            **_extract_headline_metrics(h),
            "chamfer": (scores.get("L1") or {}).get("chamfer"),
            "naming_rate": (scores.get("naming") or {}).get("rate"),
            "n_gen_parts": scores.get("n_gen_parts"),
            "n_gt_parts": scores.get("n_gt_parts"),
            "name": info.get("name"),
            "cat": info.get("cat"),
            "tier": info.get("tier"),
            "group": info.get("group"),
        }
        jobs.append(rec)
    return jobs


def summarize_rows(rows, required_protocol=None):
    """Aggregate valid rows using median for Chamfer distance and mean for all other metrics."""
    req_proto = REQUIRED_PROTOCOL if required_protocol is None else required_protocol
    valid_rows = [
        r for r in rows
        if isinstance(r, dict)
        and r.get("success") is True
        and not r.get("error")
        and r.get("evaluation_protocol", req_proto) == req_proto
    ]
    summary = {
        "n": len(valid_rows),
        "evaluation_protocol": req_proto,
        "n_valid": {},
        "aggregation": {},
    }
    for m in AGGREGATED_METRICS:
        vals = [r[m] for r in valid_rows if _finite(r.get(m))]
        reducer = statistics.median if m == "chamfer" else statistics.mean
        summary[m] = round(float(reducer(vals)), 4) if vals else None
        summary["n_valid"][m] = len(vals)
        summary["aggregation"][m] = "median" if m == "chamfer" else "mean"
    return summary


def leaderboard():
    """Build per-(model, condition, track) execution and quality leaderboard."""
    exec_counts = {}
    for model, cond, _task, track, rd in _iter_run_dirs():
        if track not in ("A1", "A2"):
            continue
        rl_path = safe_path(os.path.join(rd, "run_log.json"))
        if not rl_path or not os.path.isfile(rl_path):
            continue
        try:
            with open(rl_path, encoding="utf-8") as rf:
                rl = json.load(rf)
        except Exception:
            continue
        if not isinstance(rl, dict):
            continue
        key = (model, cond, track)
        bucket = exec_counts.setdefault(key, {"n_runs": 0, "n_success": 0})
        bucket["n_runs"] += 1
        if rl.get("success") is True:
            bucket["n_success"] += 1

    grouped_jobs = {}
    for j in scan_jobs():
        key = (j["model"], j.get("condition", ""), j["track"])
        grouped_jobs.setdefault(key, []).append(j)

    all_keys = sorted(set(exec_counts) | set(grouped_jobs))
    board = []
    for model, cond, track in all_keys:
        counts = exec_counts.get((model, cond, track), {"n_runs": 0, "n_success": 0})
        rows = grouped_jobs.get((model, cond, track), [])
        group_id = f"{model}/{cond}" if cond else model
        entry = {
            "model": model,
            "condition": cond,
            "group_id": group_id,
            "track": track,
            "n_runs": counts["n_runs"],
            "n_success": counts["n_success"],
            "exec_rate": round(counts["n_success"] / counts["n_runs"], 4) if counts["n_runs"] > 0 else None,
        }
        entry.update(summarize_rows(rows))
        board.append(entry)
    return board


def overview(jobs):
    valid_jobs = [
        j for j in jobs
        if isinstance(j, dict)
        and j.get("success") is True
        and not j.get("error")
        and j.get("evaluation_protocol", REQUIRED_PROTOCOL) == REQUIRED_PROTOCOL
    ]

    def hist(key, lo, hi, n_bin):
        bins = [0] * n_bin
        for j in valid_jobs:
            v = j.get(key)
            if not _finite(v):
                continue
            idx = max(0, min(n_bin - 1, int((v - lo) / (hi - lo) * n_bin)))
            bins[idx] += 1
        return bins

    groups = {}
    for j in valid_jobs:
        gid = j.get("group_id") or (f"{j['model']}/{j['condition']}" if j.get("condition") else j["model"])
        groups.setdefault(f"{gid}|{j['track']}", []).append(j)

    group_summaries = {gk: summarize_rows(rows) for gk, rows in sorted(groups.items())}
    return {
        "n_jobs": len(valid_jobs),
        "evaluation_protocol": REQUIRED_PROTOCOL,
        "iou_hist": hist("iou_global", 0, 1, 20),
        "f1_hist": hist("part_f1@iou0.5", 0, 1, 20),
        "group_summaries": group_summaries,
        "group_means": group_summaries,
    }


def render_prompt(task_id, track, visual_rounds=1, workflow="baseline", max_workers=None):
    """Render the complete TASK.md for (task_id, track) via agent_runner and protocol."""
    if not valid_component(task_id) or track not in ("A1", "A2"):
        return None
    if not valid_component(workflow):
        return None
    td = safe_path(os.path.join("data", "tasks", task_id))
    meta_path = safe_path(os.path.join("data", "tasks", task_id, "meta.json"))
    if not td or not os.path.isdir(td) or not meta_path or not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        cfg = protocol.condition(workflow=workflow, visual_rounds=visual_rounds, max_workers=max_workers)
        input_desc, part_req = agent_runner.build_input_desc(td, track, meta)
    except Exception:
        return None
    return (
        agent_runner.AGENT_TASK
        .replace("{INPUT_DESC}", input_desc)
        .replace("{PART_REQUIREMENT}", part_req)
        .replace("{VISUAL_ROUNDS}", str(cfg["max_visual_reviews"]))
        + protocol.workflow_instruction(cfg)
    )


def _sanitize_task_meta(meta, track):
    if not isinstance(meta, dict):
        return {}
    out = {k: meta[k] for k in ("name", "cat", "tier", "group") if k in meta}
    raw_parts = meta.get("parts") or []
    if raw_parts:
        try:
            pub = harness_inputs.public_meta(meta, track)
            out["input_protocol"] = pub["input_protocol"]
            out["guidance"] = pub["guidance"]
            out["parts"] = pub["parts"]
            return out
        except ValueError:
            pass
    sanitized_parts = []
    for part in raw_parts:
        if not isinstance(part, dict) or "name" not in part:
            continue
        entry = {"name": part["name"]}
        if track == "A1":
            for field in ("materials", "dims"):
                if field in part:
                    entry[field] = part[field]
        sanitized_parts.append(entry)
    out["parts"] = sanitized_parts
    return out


def job_detail(model, task, track, cond=""):
    if not all(valid_component(v) for v in (model, task, track)) or track not in ("A1", "A2"):
        return None
    if cond and not valid_component(cond):
        return None
    segs = (model, cond, task, track) if cond else (model, task, track)
    if any(seg.startswith("workspace") for seg in segs):
        return None
    rel_parts = (RUNS_ROOT, *segs)
    rd = safe_path(os.path.join(*rel_parts))
    if not rd or not os.path.isdir(rd):
        return None

    run_rel = _rel_to_root(rd)
    d = {
        "model": model,
        "condition": cond,
        "group_id": f"{model}/{cond}" if cond else model,
        "task": task,
        "track": track,
        "run_rel": run_rel,
    }
    for fn, key in (("scores.json", "scores"), ("run_log.json", "run_log")):
        fp = safe_path(os.path.join(rd, fn))
        if fp and os.path.isfile(fp):
            with open(fp, encoding="utf-8") as f:
                d[key] = json.load(f)

    gen_parts_map = {}
    pm_fp = safe_path(os.path.join(rd, "parts", "parts_map.json"))
    if pm_fp and os.path.isfile(pm_fp):
        try:
            with open(pm_fp, encoding="utf-8") as pmf:
                raw_map = json.load(pmf)
            if isinstance(raw_map, dict):
                for k_name, v_file in raw_map.items():
                    if isinstance(k_name, str) and isinstance(v_file, str) and valid_component(v_file):
                        gen_parts_map[k_name] = v_file
        except Exception:
            gen_parts_map = {}
    d["gen_parts_map"] = gen_parts_map

    gt_parts_dir = safe_path(os.path.join("data", "tasks", task, "parts"))
    d["gt_part_img_dir"] = (
        f"data/tasks/{task}/parts"
        if (gt_parts_dir and os.path.isdir(gt_parts_dir))
        else f"data/tasks/{task}/parts_labeled"
    )

    imgs = {}
    prev_fp = safe_path(os.path.join(rd, "preview.png"))
    if prev_fp and os.path.isfile(prev_fp):
        imgs["gen_preview"] = f"{run_rel}/preview.png"

    for view in ("front", "side", "top"):
        v_rel = os.path.join("data", "tasks", task, "views", view + ".png")
        v_fp = safe_path(v_rel)
        if v_fp and os.path.isfile(v_fp):
            imgs["gt_" + view] = f"data/tasks/{task}/views/{view}.png"

    parts_labeled = []
    meta_fp = safe_path(os.path.join("data", "tasks", task, "meta.json"))
    if meta_fp and os.path.isfile(meta_fp):
        with open(meta_fp, encoding="utf-8") as mf:
            meta = json.load(mf)
        d["task_meta"] = _sanitize_task_meta(meta, track)
        for part in meta.get("parts", []):
            pname = part.get("name", "")
            if not valid_component(pname):
                continue
            pl_fp = safe_path(os.path.join("data", "tasks", task, "parts_labeled", pname + ".png"))
            if pl_fp and os.path.isfile(pl_fp):
                parts_labeled.append({
                    "name": pname,
                    "path": f"data/tasks/{task}/parts_labeled/{pname}.png",
                })
    d["images"] = imgs
    d["parts_labeled"] = parts_labeled
    return d


class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json; charset=utf-8", code=200, extra_headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(_clean_json(body), ensure_ascii=False, allow_nan=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query, keep_blank_values=True)
        p = unquote(u.path)
        try:
            if p == "/healthz":
                return self._send({"ok": True})
            if p in ("/", "/index.html"):
                fp = safe_path("index.html", root=STATIC)
                if not fp or not os.path.isfile(fp):
                    return self._send({"error": "not found"}, code=404)
                with open(fp, "rb") as f:
                    return self._send(f.read(), "text/html; charset=utf-8")
            if p == "/api/jobs":
                return self._send(scan_jobs())
            if p == "/api/job":
                m = q.get("m", [""])[0]
                t = q.get("t", [""])[0]
                k = q.get("k", [""])[0]
                c = q.get("c", [""])[0]
                if "c" in q and c != "" and not valid_component(c):
                    return self._send({"error": "not found"}, code=404)
                detail = job_detail(m, t, k, c)
                if detail is None:
                    return self._send({"error": "not found"}, code=404)
                return self._send(detail)
            if p == "/api/overview":
                return self._send(overview(scan_jobs()))
            if p == "/api/leaderboard":
                return self._send(leaderboard())
            if p == "/api/prompt":
                task = q.get("task", [""])[0]
                track = q.get("track", ["A1"])[0]
                workflow = q.get("workflow", ["baseline"])[0]
                try:
                    visual_rounds = int(q.get("visual_rounds", ["1"])[0])
                    mw_raw = q.get("max_workers", [None])[0]
                    max_workers = int(mw_raw) if mw_raw not in (None, "") else None
                except ValueError:
                    return self._send({"error": "not found"}, code=404)
                prompt = render_prompt(
                    task, track,
                    visual_rounds=visual_rounds,
                    workflow=workflow,
                    max_workers=max_workers,
                )
                if prompt is None:
                    return self._send({"error": "not found"}, code=404)
                return self._send({"task": task, "track": track, "workflow": workflow,
                                   "visual_rounds": visual_rounds, "prompt": prompt})
            if p in ("/img", "/glb", "/file"):
                raw_rel = q.get("p", [""])[0]
                fp = safe_path(raw_rel)
                if not fp or not os.path.isfile(fp):
                    if (isinstance(raw_rel, str) and raw_rel and "\0" not in raw_rel
                            and not os.path.isabs(raw_rel)):
                        raw_segs = tuple(s for s in raw_rel.replace("\\", "/").split("/") if s and s != ".")
                        if raw_segs and ".." not in raw_segs and _is_sensitive_segments(raw_segs):
                            return self._send({"error": "forbidden"}, code=403)
                    return self._send({"error": "not found"}, code=404)
                rel_parts = tuple(_rel_to_root(fp).split("/"))
                raw_segs = tuple(s for s in raw_rel.replace("\\", "/").split("/") if s and s not in (".", ".."))
                if _is_sensitive_segments(rel_parts) or (
                        not os.path.isabs(raw_rel) and raw_segs and _is_sensitive_segments(raw_segs)):
                    return self._send({"error": "forbidden"}, code=403)
                raw_mt = mimetypes.guess_type(fp)[0] or "application/octet-stream"
                ct_low = raw_mt.lower().split(";", 1)[0].strip()
                if ct_low in UNSAFE_INLINE_MIMES or ct_low.endswith("+xml"):
                    mt = "application/octet-stream"
                    extra_hdrs = {"Content-Disposition": "attachment"}
                else:
                    mt = raw_mt
                    extra_hdrs = None
                with open(fp, "rb") as f:
                    return self._send(f.read(), mt, extra_headers=extra_hdrs)
            rel_static = p.lstrip("/")
            if rel_static:
                fp = safe_path(rel_static, root=STATIC)
                if fp and os.path.isfile(fp):
                    mt = mimetypes.guess_type(fp)[0] or "application/octet-stream"
                    with open(fp, "rb") as f:
                        return self._send(f.read(), mt)
            return self._send({"error": "not found"}, code=404)
        except Exception:
            return self._send({"error": "internal server error"}, code=500)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT, help="Project root containing data/ and runs/")
    ap.add_argument("--runs-root", default=RUNS_ROOT,
                    help="Runs directory relative to --root (supports 3-level and 4-level layouts)")
    ap.add_argument("--evaluation-protocol", default=EVALUATION_VERSION,
                    help="Required evaluation_protocol identifier for scored runs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8902)
    args = ap.parse_args()
    ROOT = os.path.realpath(args.root)
    RUNS_ROOT = args.runs_root
    REQUIRED_PROTOCOL = args.evaluation_protocol
    print(f"PartGround viewer @ http://{args.host}:{args.port} (root={ROOT}, runs={RUNS_ROOT})", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
