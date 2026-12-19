#!/usr/bin/env python3
"""散件检测：识别主体外围散落未装配组件的资产。
度量部件中心到主簇参考中心的距离：主簇为距中心不超过 R 的部件集合
（R = max(3×中位距离, 主簇最大部件尺寸的 0.75)）；
若存在主簇外散件且最近散件距离超过 2×R，则判定为散件布局。
用法: python3 detect_scatter.py --ids <id文件> [--workers 4]
输出: data/audit/scatter.json = {id: {n_out, out_names, r_main, d_min_out}}
"""
import argparse
import json
import math
import os
import statistics

import common as C


def analyze(parts):
    if len(parts) < 2:
        return None
    if len(parts) == 2:
        p0, p1 = parts[0], parts[1]
        s0 = max(p0["dims"], default=0.0)
        s1 = max(p1["dims"], default=0.0)
        anchor, other = (p0, p1) if s0 >= s1 else (p1, p0)
        r_main = max(0.75 * (s0 + s1), 1e-6)
        d_pair = math.dist(anchor["center"], other["center"])
        if d_pair > 2 * r_main:
            return {
                "n_out": 1,
                "out_names": [other["name"]],
                "r_main": round(r_main, 3),
                "d_min_out": round(d_pair, 3),
            }
        return None

    cx = statistics.median(p["center"][0] for p in parts)
    cy = statistics.median(p["center"][1] for p in parts)
    cz = statistics.median(p["center"][2] for p in parts)
    dists = [math.dist(p["center"], (cx, cy, cz)) for p in parts]
    ds = sorted(dists)
    med = ds[len(ds) // 2]
    main_idx = [i for i, d in enumerate(dists) if d <= max(3 * med, 1e-6)]
    if len(main_idx) == len(parts):
        return None
    r_main = max((dists[i] for i in main_idx), default=0.0)
    max_dim = max((max(parts[i]["dims"]) for i in main_idx), default=0.0)
    r_main = max(r_main, 0.75 * max_dim)
    out_idx = [i for i, d in enumerate(dists) if d > max(3 * med, r_main)]
    if not out_idx:
        return None
    d_min = min(dists[i] for i in out_idx)
    if d_min > 2 * r_main:
        return {
            "n_out": len(out_idx),
            "out_names": [parts[i]["name"] for i in out_idx][:8],
            "r_main": round(r_main, 3),
            "d_min_out": round(d_min, 3),
        }
    return None


def do_one(aid):
    if C.is_excluded(aid):
        return {}
    td = C.task_dir(aid)
    blend = os.path.join(td, "asset.blend")
    if not os.path.exists(blend):
        return None
    ok, out = C.run_blender("dump_centers.py", [blend], capture=True, timeout=600)
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("CENTERS_JSON=")), None)
    if not ok or not line:
        return None
    return analyze(json.loads(line[len("CENTERS_JSON="):])) or {}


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
    C.log(f"detect_scatter: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    dst = os.path.join(C.ROOT, "data", "audit", "scatter.json")
    _, merged, n_err = _merge_audit_dict(results, dst)
    C.log(f"detect_scatter done: scattered={len(merged)} err={n_err} -> {dst}")


if __name__ == "__main__":
    main()
