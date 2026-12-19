#!/usr/bin/env python3
"""阶段 1a：单物体过滤。
渲染候选资产三角度环绕图，由 VLM 判定「单一完整物体」或「多物体集合/场景」，剔除集合体。
用法: python3 s1a_filter.py --ids <id文件> [--workers 4]
产物: data/tasks/<id>/meta.json（filter 字段）+ work/filter/orbit_*.png
幂等：已有合法布尔 filter 结论的任务跳过。
"""
import argparse
import os
import sys

import common as C

_parse_bool = C._parse_bool

PROMPT = """这是一个 3D 资产「{name}」从三个不同角度渲染的图片。
请判断它属于哪一类：
A. 单个物体——单一完整物体（如家具、载具、器械、建筑构件、动物或角色等独立个体，内部可以由多个零部件组成）；
B. 多个独立物体的集合/场景——如桌椅套装、房间布置、货架陈列、一堆互不相关的物品。
只返回 JSON：{{"single": true/false, "reason": "一句话理由"}}（A→true，B→false）"""


def do_one(aid, meta):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    existing = m.get("filter")
    if isinstance(existing, dict) and isinstance(existing.get("single"), bool):
        return existing
    src = C.source_blend(aid)
    wd = os.path.join(td, "work", "filter")
    views = [os.path.join(wd, f"orbit_{a}.png") for a in (0, 120, 240)]
    if not all(os.path.exists(v) for v in views):
        ok, tail = C.run_blender(
            "render_views.py",
            [src, wd, "--mode", "orbit", "--azimuths", "0,120,240",
             "--elevation", "25", "--resolution", "768"],
            log_path=os.path.join(C.ROOT, "logs", f"s1a_{aid}.log"))
        if not ok:
            raise RuntimeError(f"render_views failed: {tail[-300:]}")
    verdict = C.parse_json_loose(C.vlm_ask(PROMPT.format(name=meta.get("name", "")), views))
    verdict["single"] = _parse_bool(verdict.get("single"), "single")
    m.update({
        "id": aid,
        "cat": meta.get("cat"),
        "name": meta.get("name"),
        "license": meta.get("license"),
        "source_blend": src,
        "filter": verdict,
    })
    C.save_json(m, mpath)
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cands = C.load_candidates()
    ids = [i for i in C.read_id_file(args.ids) if i in cands]
    C.log(f"s1a: {len(ids)} candidates, workers={args.workers}")

    results = C.run_pool(ids, lambda i: do_one(i, cands[i]), workers=args.workers)
    n_single = sum(1 for _, s, v in results if s == "ok" and isinstance(v, dict) and v.get("single") is True)
    n_drop = sum(1 for _, s, v in results if s == "ok" and isinstance(v, dict) and v.get("single") is False)
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("skip"))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"s1a done: single={n_single} drop={n_drop} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:160]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
