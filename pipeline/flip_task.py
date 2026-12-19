#!/usr/bin/env python3
"""朝向校正工具：直接在当前 asset.blend 上施加补充刚体旋转，
通过 dump_centers.py 同步更新 meta.json 中各部件的世界中心与尺寸，
将每次非零翻转按序追加进 orientation.flip_corrections，清理旧图像缓存后重新渲染三视图、
合成部件图并同步重建 parts_labeled/。
用法: python3 flip_task.py --task <id> [--rx <deg>] [--ry <deg>] [--rz <deg>]
"""
import argparse
import json
import os
import shutil

import common as C
import label_parts
import s2_render


def flip_one(task_id, rx=0.0, ry=0.0, rz=0.0):
    td = C.task_dir(task_id)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    blend = os.path.join(td, "asset.blend")
    if not os.path.exists(blend):
        raise FileNotFoundError(f"asset.blend missing for {task_id}")
    if not m.get("parts"):
        raise RuntimeError(f"meta.json has no parts for {task_id}")

    ok, tail = C.run_blender(
        "apply_rotation.py",
        [blend, rx, ry, rz],
        log_path=os.path.join(C.ROOT, "logs", f"flip_{task_id[:8]}.log"),
    )
    if not ok:
        raise RuntimeError(f"apply_rotation failed: {tail[-200:]}")

    ok, out = C.run_blender("dump_centers.py", [blend], capture=True, timeout=600)
    out = out or ""
    line = next((ln for ln in out.splitlines() if ln.startswith("CENTERS_JSON=")), None)
    if not ok or not line:
        raise RuntimeError(f"dump_centers failed: {out[-200:]}")
    centers_map = {c["name"]: c for c in json.loads(line[len("CENTERS_JSON="):])}
    for p in m["parts"]:
        info = centers_map.get(p["name"]) or centers_map.get(p.get("source_name"))
        if info:
            p["center"] = info["center"]
            p["dims"] = info["dims"]

    parts_wd = os.path.join(td, "work", "parts")
    for target in (
        os.path.join(td, "views"),
        os.path.join(td, "parts"),
        os.path.join(td, "parts_labeled"),
        os.path.join(parts_wd, "iso"),
        os.path.join(parts_wd, "ctx"),
        os.path.join(parts_wd, "parts_meta.json"),
    ):
        if os.path.isdir(target):
            shutil.rmtree(target)
        elif os.path.isfile(target):
            os.remove(target)

    ok, tail = C.run_blender(
        "render_parts.py",
        [blend, parts_wd, "--alpha", "0.3", "--resolution", "1024"],
        log_path=os.path.join(C.ROOT, "logs", f"flip_parts_{task_id[:8]}.log"),
    )
    if not ok:
        raise RuntimeError(f"render_parts failed: {tail[-200:]}")

    ori = m.setdefault("orientation", {})
    history = ori.get("flip_corrections")
    if not isinstance(history, list):
        history = []
        prev = ori.get("flip_correction")
        if isinstance(prev, list):
            history.extend(s for s in prev if isinstance(s, dict))
        elif isinstance(prev, dict) and any(float(prev.get(k) or 0) for k in ("rx", "ry", "rz")):
            history.append({
                "rx": float(prev.get("rx") or 0),
                "ry": float(prev.get("ry") or 0),
                "rz": float(prev.get("rz") or 0),
            })
    step = {"rx": float(rx), "ry": float(ry), "rz": float(rz)}
    if any((step["rx"], step["ry"], step["rz"])):
        history.append(step)
    ori["flip_corrections"] = history
    ori["flip_correction"] = step
    m.pop("stage2", None)
    C.save_json(m, mpath)

    s2_render.do_one(task_id)
    label_parts.build_one(task_id, 384)
    print(f"FLIP_OK {task_id[:8]} rx={rx} ry={ry} rz={rz}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--rx", type=float, default=0)
    ap.add_argument("--ry", type=float, default=0)
    ap.add_argument("--rz", type=float, default=0)
    args = ap.parse_args()
    flip_one(args.task, args.rx, args.ry, args.rz)


if __name__ == "__main__":
    main()
