#!/usr/bin/env python3
"""任务场景重生成工具：从源资产拷贝初始场景，按记录的刚体旋转角（支持单步或多步 flip_correction(s)）
重放姿态变换，先行移除不在保留清单中的骨骼控制柄，再重新渲染部件特写与上下文定位图，
剥离由非网格烘焙生成的条目后重放原始 MESH 语义名称映射，清理下游三视图、部件合成图及带标签部件图。
用法: python3 replay_task.py --ids <id文件> [--workers 2]
"""
import argparse
import json
import os
import shutil
import sys

import common as C


def _iter_flip_steps(ori):
    steps = []
    raw_list = ori.get("flip_corrections")
    if isinstance(raw_list, list):
        steps.extend(s for s in raw_list if isinstance(s, dict))
    else:
        raw_single = ori.get("flip_correction")
        if isinstance(raw_single, list):
            steps.extend(s for s in raw_single if isinstance(s, dict))
        elif isinstance(raw_single, dict):
            steps.append(raw_single)
    return steps


def do_one(aid):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    if m.get("repaired"):
        return "skip:done"
    ori = m.get("orientation") or {}
    if not (m.get("parts") and ori.get("done") is True):
        return "skip:not_ready"
    blend = os.path.join(td, "asset.blend")
    src = m["source_blend"]
    renames_path = os.path.join(td, "work", "parts", "renames.json")
    if not os.path.exists(renames_path):
        raise RuntimeError("no renames.json to replay")

    # 剥离由非网格烘焙生成的部件条目及其映射，确定原始保留 MESH 源名集合
    baked_srcs = {p["source_name"] for p in m.get("parts", []) if p.get("baked_from_nonmesh")}
    if baked_srcs:
        m["parts"] = [p for p in m["parts"] if not p.get("baked_from_nonmesh")]
        m["n_parts"] = len(m["parts"])
    kept_srcs = {p["source_name"] for p in m.get("parts", [])}
    renames = C.load_json(renames_path, {}) or {}
    if baked_srcs:
        renames = {k: v for k, v in renames.items() if k not in baked_srcs}
        C.save_json(renames, renames_path)

    bak = blend + ".bak"
    if os.path.exists(blend) and not os.path.exists(bak):
        shutil.copy2(blend, bak)
    shutil.copy2(src, blend)

    ok, tail = C.run_blender(
        "apply_rotation.py",
        [blend, ori.get("fix_x", 0), ori.get("fix_y", 0), ori.get("rz", 0)],
        log_path=os.path.join(C.ROOT, "logs", f"replay_rot_{aid}.log"),
    )
    if not ok:
        raise RuntimeError(f"apply_rotation replay failed: {tail[-200:]}")

    for idx, flip in enumerate(_iter_flip_steps(ori)):
        frx = float(flip.get("rx") or 0)
        fry = float(flip.get("ry") or 0)
        frz = float(flip.get("rz") or 0)
        if any((frx, fry, frz)):
            ok, tail = C.run_blender(
                "apply_rotation.py",
                [blend, frx, fry, frz],
                log_path=os.path.join(C.ROOT, "logs", f"replay_flip_{aid}_{idx}.log"),
            )
            if not ok:
                raise RuntimeError(f"apply_rotation flip replay failed: {tail[-200:]}")

    parts_wd = os.path.join(td, "work", "parts")
    os.makedirs(parts_wd, exist_ok=True)

    # 在重渲部件图前先行检测并移除不在保留清单中的骨骼控制柄，防止 ctx 图混入控制柄残影
    ok_w, out_w = C.run_blender("detect_rig_widgets.py", [blend], capture=True, timeout=600)
    out_w = out_w or ""
    line_w = next((ln for ln in out_w.splitlines() if ln.startswith("WIDGETS_JSON=")), None)
    if not ok_w or not line_w:
        raise RuntimeError("detect_rig_widgets failed during replay")
    widgets = set(json.loads(line_w[len("WIDGETS_JSON="):]))
    remove_widgets = sorted(w for w in widgets if w not in kept_srcs)
    if remove_widgets:
        rem_wpath = os.path.join(parts_wd, "replay_remove_widgets.json")
        C.save_json(remove_widgets, rem_wpath)
        ok_rm, out_rm = C.run_blender(
            "remove_objects.py",
            [blend, rem_wpath],
            capture=True,
            timeout=600,
            log_path=os.path.join(C.ROOT, "logs", f"replay_rig_{aid}.log"),
        )
        out_rm = out_rm or ""
        if not ok_rm or "REMOVED_JSON=" not in out_rm:
            raise RuntimeError(f"remove_objects failed during replay: {out_rm[-200:]}")

    for d in (
        os.path.join(parts_wd, "iso"),
        os.path.join(parts_wd, "ctx"),
        os.path.join(parts_wd, "parts_meta.json"),
    ):
        if os.path.isdir(d):
            shutil.rmtree(d)
        elif os.path.isfile(d):
            os.remove(d)
    ok, tail = C.run_blender(
        "render_parts.py",
        [blend, parts_wd, "--alpha", "0.3", "--resolution", "1024"],
        log_path=os.path.join(C.ROOT, "logs", f"replay_parts_{aid}.log"),
    )
    if not ok:
        raise RuntimeError(f"render_parts replay failed: {tail[-200:]}")

    applied = C.apply_renames(
        blend,
        renames,
        renames_path,
        log_path=os.path.join(C.ROOT, "logs", f"replay_ren_{aid}.log"),
    )
    C.sync_work_parts_renames(parts_wd, applied)

    audit = C.load_json(os.path.join(C.ROOT, "data", "audit", "unhidden.json"), {})
    hidden_objs = set(audit.get(aid, []))
    if hidden_objs:
        for p in m["parts"]:
            if p["source_name"] in hidden_objs or p["name"] in hidden_objs:
                p["hidden_in_source"] = True
    for d in (
        os.path.join(td, "views"),
        os.path.join(td, "parts"),
        os.path.join(td, "parts_labeled"),
    ):
        if os.path.isdir(d):
            shutil.rmtree(d)
    for key in (
        "stage2",
        "rig_precleaned",
        "rig_fixed",
        "rig_widgets_removed",
        "nonmesh_baked",
        "nonmesh_baked_count",
        "pending_baked_parts",
    ):
        m.pop(key, None)
    m["repaired"] = True
    C.save_json(m, mpath)
    return "replayed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"replay_task: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    n_ok = sum(1 for _, s, v in results if s == "ok" and v == "replayed")
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("skip"))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"replay_task done: replayed={n_ok} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:160]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
