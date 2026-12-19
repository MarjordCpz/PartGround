#!/usr/bin/env python3
"""非网格可渲染对象审计：扫描任务场景中的可见 CURVE/SURFACE/META/FONT/GPENCIL 对象。
用法: python3 detect_nonmesh_pool.py --ids <id文件> [--workers 4]
输出: data/audit/nonmesh.json = {id: [{name, type, ...}]}
"""
import argparse
import json
import os

import common as C


def do_one(aid):
    if C.is_excluded(aid):
        return []
    td = C.task_dir(aid)
    blend = os.path.join(td, "asset.blend")
    if not os.path.exists(blend):
        return None
    ok, out = C.run_blender("detect_nonmesh.py", [blend], capture=True, timeout=600)
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("NONMESH_JSON=")), None)
    if not ok or not line:
        return None
    return json.loads(line[len("NONMESH_JSON="):])


def _merge_audit_dict(results, dst):
    found, clean_ids, n_err = {}, set(), 0
    for aid, s, v in results:
        if s != "ok" or v is None:
            n_err += 1
        elif v:
            found[aid] = v
        else:
            clean_ids.add(aid)
    merged = C.load_json(dst, {}) or {}
    for aid in clean_ids:
        merged.pop(aid, None)
    merged.update(found)
    C.save_json(merged, dst)
    return found, merged, n_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"detect_nonmesh_pool: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    dst = os.path.join(C.ROOT, "data", "audit", "nonmesh.json")
    found, merged, n_err = _merge_audit_dict(results, dst)
    C.log(f"detect_nonmesh_pool done: tasks_with_nonmesh={len(found)} total={len(merged)} err={n_err} -> {dst}")


if __name__ == "__main__":
    main()
