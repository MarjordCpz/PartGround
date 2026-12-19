#!/usr/bin/env python3
"""渲染质量检查（QC）：使用 VLM 审查任务标准三视图（front/side/top），
标记空白、重影畸变、取景不当或朝向异常的任务，并在结果中记录三张视图的 SHA-256；
当三视图缺失时记录 ok=None 以便补齐后自动重试，源视图内容更新后自动重新质检。
用法:
  python3 qc_taskset.py --ids <id文件> [--workers 8] [--out data/audit/qc_taskset.json]
  python3 qc_taskset.py --proposal data/audit/taskset_proposal.json [--workers 16]
产物: data/audit/qc_taskset.json = {id: {"ok": bool|None, "issues": [...], "note": str, "view_hashes": {...}}}
"""
import argparse
import fcntl
import hashlib
import os
import sys

import common as C

_parse_bool = C._parse_bool
VIEW_NAMES = ("front", "side", "top")

PROMPT = """这是一个 3D 题目的标准三视图（front/side/top）。
请检查渲染质量，逐项判断是否有以下问题：
1. blank：某张图几乎全空/主体不可见
2. ghost：画面里出现重复/幽灵/拉长的畸形物体
3. framing：主体过小（不到画面 1/4）或严重偏心/被裁切
4. orientation：物体明显翻倒/躺倒（相对它的正常使用姿态）
只返回 JSON：{"ok": true/false, "issues": ["blank_front", ...] 或 [], "note": "一句话"}"""


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _views_hashes(td):
    hashes = {}
    for v in VIEW_NAMES:
        p = os.path.join(td, "views", f"{v}.png")
        if not (os.path.isfile(p) and os.path.getsize(p) > 0):
            return None
        hashes[v] = _file_sha256(p)
    return hashes


def _is_qc_fresh(tid, existing):
    prev = (existing or {}).get(tid)
    if not isinstance(prev, dict) or not isinstance(prev.get("ok"), bool):
        return False
    cur_hashes = _views_hashes(C.task_dir(tid))
    return cur_hashes is not None and prev.get("view_hashes") == cur_hashes


def do_one(t):
    tid = t["id"] if isinstance(t, dict) else str(t)
    if C.is_excluded(tid):
        return "skip:excluded"
    td = C.task_dir(tid)
    vhashes = _views_hashes(td)
    if vhashes is None:
        return {"ok": None, "issues": ["missing_views"], "note": "三视图缺失"}
    views = [os.path.join(td, "views", f"{v}.png") for v in VIEW_NAMES]
    try:
        ans = C.parse_json_loose(C.vlm_ask(PROMPT, views, max_tokens=8000))
        ok_val = _parse_bool(ans.get("ok"), "ok")
        issues = ans.get("issues")
        if issues is None:
            issues = []
        elif not isinstance(issues, list):
            raise ValueError(f"Field 'issues' must be a list, got {type(issues).__name__}")
        return {
            "ok": ok_val,
            "issues": issues,
            "note": str(ans.get("note") or ""),
            "view_hashes": vhashes,
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": None, "issues": ["vlm_err"], "note": repr(e)[:120]}


def _load_tasks(args):
    if args.ids:
        tasks = []
        for tid in C.read_id_file(args.ids):
            if C.is_excluded(tid):
                continue
            td = C.task_dir(tid)
            if not os.path.isdir(td):
                continue
            m = C.load_json(os.path.join(td, "meta.json"), {})
            if (m.get("filter") or {}).get("single") is not True:
                continue
            tasks.append({"id": tid})
        return tasks
    return [
        t for t in C.load_json(args.proposal, {"tasks": []}).get("tasks", [])
        if not C.is_excluded(t["id"])
    ]


def _merge_save_qc(updates, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    lock_path = out_path + ".lock"
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            merged = C.load_json(out_path, {}) or {}
            merged.update(updates)
            C.save_json(merged, out_path)
            return merged
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=None, help="每行一个任务 ID 的文本清单")
    ap.add_argument("--proposal", default=os.path.join(C.ROOT, "data", "audit", "taskset_proposal.json"))
    ap.add_argument("--out", default=os.path.join(C.ROOT, "data", "audit", "qc_taskset.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    all_tasks = _load_tasks(args)
    existing = {} if args.force else (C.load_json(args.out, {}) or {})
    todo = [t for t in all_tasks if not _is_qc_fresh(t["id"], existing)]
    n_skip = len(all_tasks) - len(todo)
    C.log(f"qc_taskset: total={len(all_tasks)} todo={len(todo)} skip={n_skip}, workers={args.workers}")
    results = C.run_pool(todo, do_one, workers=args.workers) if todo else []

    updates, n_ok, n_bad, n_err = {}, 0, 0, 0
    for t, s, v in results:
        if s == "ok" and v == "skip:excluded":
            n_skip += 1
            continue
        if s != "ok" or not isinstance(v, dict):
            v = {"ok": None, "issues": ["runner_err"], "note": str(v)[:120]}
        updates[t["id"]] = v
        if v["ok"] is True:
            n_ok += 1
        elif v["ok"] is False:
            n_bad += 1
        else:
            n_err += 1
    if updates or not os.path.exists(args.out):
        _merge_save_qc(updates, args.out)
    C.log(f"qc_taskset done: ok={n_ok} bad={n_bad} skip={n_skip} err={n_err} -> {args.out}")
    for tid, v in sorted(updates.items(), key=lambda x: x[0]):
        if v["ok"] is not True:
            C.log(f"  {'FAIL' if v['ok'] is False else 'ERR'} {tid[:8]} {v['issues']} {v['note'][:60]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
