#!/usr/bin/env python3
"""渲染可见性审计：对比源资产与任务场景中各网格对象的 hide_render 状态一致性。
用法: python3 detect_unhidden.py --ids <id文件> [--workers 4]
输出: data/audit/unhidden.json = {task_id: [状态不一致的源对象名列表]}
"""
import argparse
import json
import os

import common as C


def do_one(aid):
    if C.is_excluded(aid):
        return []
    td = C.task_dir(aid)
    m = C.load_json(os.path.join(td, "meta.json"), {})
    blend = os.path.join(td, "asset.blend")
    src = m.get("source_blend")
    if not (src and os.path.exists(blend)):
        return None
    name_map = {p["source_name"]: p["name"] for p in (m.get("parts") or [])}
    map_path = os.path.join(td, "work", "hidden_name_map.json")
    C.save_json(name_map, map_path)
    ok, out = C.run_blender("compare_hidden.py", [src, blend, map_path], capture=True, timeout=600)
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("MISMATCH_JSON=")), None)
    if not ok or not line:
        return None
    return json.loads(line[len("MISMATCH_JSON="):])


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
    C.log(f"detect_unhidden: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    dst = os.path.join(C.ROOT, "data", "audit", "unhidden.json")
    _, merged, n_err = _merge_audit_dict(results, dst)
    C.log(f"detect_unhidden done: affected={len(merged)} detect_err={n_err} -> {dst}")


if __name__ == "__main__":
    main()
