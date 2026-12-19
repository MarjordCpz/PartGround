#!/usr/bin/env python3
"""标准三视图重渲染工具：对指定任务的 asset.blend 重新渲染 front/side/top 三视图并写入 views/。
用法: python3 refresh_views.py --ids <id文件> [--workers 3]
"""
import argparse
import os
import sys

import common as C


def do_one(aid):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    blend = os.path.join(td, "asset.blend")
    if not os.path.exists(blend):
        return "skip:no_blend"
    ok, tail = C.run_blender(
        "render_views.py",
        [blend, os.path.join(td, "views"), "--mode", "three", "--resolution", "1024"],
        log_path=os.path.join(C.ROOT, "logs", f"rv_{aid}.log"))
    if not ok:
        raise RuntimeError(f"render_views failed: {tail[-200:]}")
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"refresh_views: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    n_ok = sum(1 for _, s, v in results if s == "ok" and v == "ok")
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("skip"))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"refresh_views done: ok={n_ok} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:140]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
