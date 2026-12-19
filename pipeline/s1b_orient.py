#!/usr/bin/env python3
"""阶段 1b：朝向标准化（两阶段刚体旋转）。
阶段一：8 方位环绕渲染 → VLM 判定竖立状态 → 绕 X/Y 轴刚体扶正；
阶段二：扶正后重新环绕渲染 → VLM 判定正面视角 → 绕 Z 轴将正面转至 +X。
全程仅执行整体刚体旋转（+X 正面，+Z 向上），不改名、不平移、不缩放。
当朝向更新或重新从源资产拷贝场景时，自动重置中间朝向状态并清理下游缓存。
用法: python3 s1b_orient.py --ids <id文件> [--workers 2] [--force]
产物: data/tasks/<id>/asset.blend（标准位姿）+ meta.json 的 orientation 字段。
"""
import argparse
import os
import shutil
import sys

import common as C

_parse_bool = C._parse_bool

N_VIEWS = 8
AZ_STEP = 360 // N_VIEWS
AZIMUTHS = ",".join(str(a) for a in range(0, 360, AZ_STEP))

PROMPT_UPRIGHT = """这是一个 3D 物体「{name}」环绕一周渲染的 {n} 张图（方位角依次间隔 {step}°）。
请判断：物体是否处于正常竖立状态（顶部朝上、按它日常使用时的姿态）？
如果倒了/躺了/侧翻了，给出把它扶正需要绕 X 轴和 Y 轴旋转的角度（度，0~359，可为 0）。
只返回 JSON：{{"upright": true/false, "fix_x": 度数, "fix_y": 度数}}"""

PROMPT_FRONT = """这是一个 3D 物体「{name}」（已竖立）环绕一周渲染的 {n} 张图（第 1~{n} 张，方位角依次间隔 {step}°）。
哪一张图最展示该物体的【正面】（人们习惯认定的朝向：车头的行进方向、柜子的开门面、
椅子的入座面、电器的显示屏面、动物/人偶的脸朝向）？
只返回 JSON：{{"front_view": 图序号1-{n}}}"""


def _invalidate_downstream(td, m):
    """朝向发生变化时，同步清理依赖旧位姿的下游图像缓存与命名状态。"""
    for rel_dir in (
        ("parts",),
        ("parts_labeled",),
        ("views",),
        ("work", "parts", "iso"),
        ("work", "parts", "ctx"),
    ):
        p = os.path.join(td, *rel_dir)
        if os.path.isdir(p):
            shutil.rmtree(p)
    for rel_file in (
        ("work", "parts", "parts_meta.json"),
        ("work", "parts", "parts_meta_full.json"),
        ("work", "parts", "renames.json"),
        ("work", "parts", "candidate_names.json"),
    ):
        p = os.path.join(td, *rel_file)
        if os.path.isfile(p):
            os.remove(p)
    for key in (
        "parts",
        "n_parts",
        "names_verified",
        "candidate_names_ready",
        "rig_precleaned",
        "rig_fixed",
        "rig_widgets_removed",
        "stage2",
    ):
        m.pop(key, None)


def render_orbit(blend, wd, log_name):
    views = [os.path.join(wd, f"orbit_{a}.png") for a in range(0, 360, AZ_STEP)]
    if not all(os.path.exists(v) for v in views):
        ok, tail = C.run_blender(
            "render_views.py",
            [blend, wd, "--mode", "orbit", "--azimuths", AZIMUTHS,
             "--elevation", "20", "--resolution", "640"],
            log_path=os.path.join(C.ROOT, "logs", log_name))
        if not ok:
            raise RuntimeError(f"render_views failed: {tail[-300:]}")
    return views


def apply(blend, rx, ry, rz, aid, tag):
    if not any((rx, ry, rz)):
        return
    ok, tail = C.run_blender(
        "apply_rotation.py", [blend, rx, ry, rz],
        log_path=os.path.join(C.ROOT, "logs", f"s1b_{tag}_{aid}.log"))
    if not ok:
        raise RuntimeError(f"apply_rotation({tag}) failed: {tail[-300:]}")


def do_one(aid, force=False):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    if (m.get("filter") or {}).get("single") is not True:
        return "skip:not_single"

    blend = os.path.join(td, "asset.blend")
    if force:
        for d in (os.path.join(td, "work", "orient1"), os.path.join(td, "work", "orient2")):
            if os.path.isdir(d):
                shutil.rmtree(d)
        m["orientation"] = {}
    ori = m.setdefault("orientation", {})
    if ori.get("done") is True and os.path.exists(blend):
        return "skip:done"

    os.makedirs(td, exist_ok=True)
    if not os.path.exists(blend):
        ori.clear()
        orient2_dir = os.path.join(td, "work", "orient2")
        if os.path.isdir(orient2_dir):
            shutil.rmtree(orient2_dir)
        shutil.copy2(m["source_blend"], blend)
    elif "upright" not in ori:
        shutil.copy2(m["source_blend"], blend)

    _invalidate_downstream(td, m)

    # 阶段一：扶正至 +Z 向上
    if "upright" not in ori:
        views = render_orbit(blend, os.path.join(td, "work", "orient1"), f"s1b_up_{aid}.log")
        ans = C.parse_json_loose(C.vlm_ask(
            PROMPT_UPRIGHT.format(name=m.get("name", ""), n=N_VIEWS, step=AZ_STEP), views,
            max_tokens=64000))
        upright = _parse_bool(ans.get("upright"), "upright")
        fix_x = float(ans.get("fix_x") or 0) % 360
        fix_y = float(ans.get("fix_y") or 0) % 360
        apply(blend, fix_x, fix_y, 0, aid, "up")
        ori.update({"upright": upright, "fix_x": fix_x, "fix_y": fix_y, "done": False})
        C.save_json(m, mpath)

    # 阶段二：选定正面并绕 Z 轴转至 +X
    views = render_orbit(blend, os.path.join(td, "work", "orient2"), f"s1b_front_{aid}.log")
    ans = C.parse_json_loose(C.vlm_ask(
        PROMPT_FRONT.format(name=m.get("name", ""), n=N_VIEWS, step=AZ_STEP), views,
        max_tokens=64000))
    front = int(ans["front_view"])
    if not (1 <= front <= N_VIEWS):
        raise ValueError(f"front_view out of range: {front}")
    rz = (360 - (front - 1) * AZ_STEP) % 360
    apply(blend, 0, 0, rz, aid, "front")
    ori.update({"front_view": front, "rz": rz, "done": True})
    C.save_json(m, mpath)
    return ori


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"s1b: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, lambda i: do_one(i, force=args.force), workers=args.workers)
    n_ok = sum(1 for _, s, v in results if s == "ok" and not str(v).startswith("skip"))
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("skip"))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"s1b done: oriented={n_ok} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:160]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
