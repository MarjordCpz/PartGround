#!/usr/bin/env python3
"""几何形变审计：对比源资产与任务场景对应部件的包围盒主尺寸，检查是否存在非刚体形变。
用法: python3 detect_distortion.py --ids <id文件> [--workers 4]
输出: data/audit/distortion.json = {task_id: [形变对象列表]}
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
    parts = m.get("parts") or []
    if not (src and os.path.exists(blend) and parts):
        return None
    name_map = {p["source_name"]: p["name"] for p in parts}
    map_path = os.path.join(td, "work", "audit_name_map.json")
    C.save_json(name_map, map_path)
    ok, out = C.run_blender("audit_distortion.py", [src, blend, map_path],
                            capture=True, timeout=900)
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("DISTORT_JSON=")), None)
    if not ok or not line:
        return None
    return json.loads(line[len("DISTORT_JSON="):])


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
    C.log(f"detect_distortion: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    dst = os.path.join(C.ROOT, "data", "audit", "distortion.json")
    _, merged, n_err = _merge_audit_dict(results, dst)
    C.log(f"detect_distortion done: affected={len(merged)} detect_err={n_err} -> {dst}")


if __name__ == "__main__":
    main()
