#!/usr/bin/env python3
"""共享网格数据块审计：批量执行 detect_shared_mesh.py，输出包含共享 Mesh 数据块的任务列表。
用法: python3 detect_shared_pool.py --ids <id文件> [--workers 4]
输出: data/audit/shared_mesh.json = [id, ...]
"""
import argparse
import json
import os

import common as C


def do_one(aid):
    if C.is_excluded(aid):
        return False
    td = C.task_dir(aid)
    blend = os.path.join(td, "asset.blend")
    if not os.path.exists(blend):
        return None
    ok, out = C.run_blender("detect_shared_mesh.py", [blend], capture=True, timeout=600)
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("SHARED_JSON=")), None)
    if not ok or not line:
        return None
    return bool(json.loads(line[len("SHARED_JSON="):]).get("has_shared"))


def _merge_audit_list(results, dst):
    found, clean_ids, n_err = set(), set(), 0
    for aid, s, v in results:
        if s != "ok" or v is None:
            n_err += 1
        elif v:
            found.add(aid)
        else:
            clean_ids.add(aid)
    old = set(C.load_json(dst, []) or [])
    merged = sorted((old - clean_ids) | found)
    C.save_json(merged, dst)
    return found, merged, n_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"detect_shared_pool: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    dst = os.path.join(C.ROOT, "data", "audit", "shared_mesh.json")
    found, merged, n_err = _merge_audit_list(results, dst)
    C.log(f"detect_shared_pool done: shared={len(found)} (merged {len(merged)}) err={n_err} -> {dst}")


if __name__ == "__main__":
    main()
