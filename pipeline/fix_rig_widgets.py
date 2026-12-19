#!/usr/bin/env python3
"""骨骼控制柄清理与单部件资产剔除。
支持在部件命名前（orientation.done=true 后直接基于场景几何对象）与部件命名后（基于 meta.json 的 parts）运行：
识别并从 asset.blend（及已生成的 meta.json / 部件图像）中同步移除骨骼控制柄（rig widget）；
移除控制柄后若剩余有效几何部件不足 2 个（含 0 个或 1 个部件的单网格或纯绑定资产），
将其标记 excluded 并移入 data/excluded/{single_mesh,rig_only}/。
用法: python3 fix_rig_widgets.py --ids <id文件> [--workers 4]
"""
import argparse
import json
import os
import shutil
import sys

import common as C


def _is_widget_part(part, widgets):
    src = part.get("source_name") or ""
    nm = part.get("name") or ""
    return (
        src in widgets
        or nm in widgets
        or src.startswith("WGT")
        or nm.startswith("WGT")
    )


def _exclude_task(aid, td, m, mpath, subdir, reason, n_keep):
    m["excluded"] = reason
    C.save_json(m, mpath)
    dst_dir = os.path.join(C.ROOT, "data", "excluded", subdir)
    os.makedirs(dst_dir, exist_ok=True)
    dst_task = os.path.join(dst_dir, aid)
    if os.path.exists(dst_task):
        shutil.rmtree(dst_task)
    shutil.move(td, dst_task)
    return f"excluded({n_keep})"


def _remove_blend_objects(aid, td, blend, remove_targets):
    rem_path = os.path.join(td, "work", "parts", "remove_widgets.json")
    C.save_json(remove_targets, rem_path)
    ok, rem_out = C.run_blender(
        "remove_objects.py",
        [blend, rem_path],
        capture=True,
        timeout=600,
        log_path=os.path.join(C.ROOT, "logs", f"rig_remove_{aid}.log"),
    )
    rem_out = rem_out or ""
    rem_line = next((ln for ln in rem_out.splitlines() if ln.startswith("REMOVED_JSON=")), None)
    if not ok or not rem_line:
        raise RuntimeError(f"remove_objects failed: {rem_out[-200:]}")
    return json.loads(rem_line[len("REMOVED_JSON="):])


def do_one(aid):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    blend = os.path.join(td, "asset.blend")

    # 分支一：命名阶段之前运行（已完成朝向标准化，尚未写入 m["parts"]）
    if "parts" not in m:
        ori = m.get("orientation")
        if not (isinstance(ori, dict) and ori.get("done") is True and os.path.exists(blend)):
            return "skip:not_ready"
        if m.get("rig_precleaned"):
            return "skip:done"

        ok_d, out_d = C.run_blender("dump_parts.py", [blend], capture=True, timeout=600)
        out_d = out_d or ""
        line_d = next((ln for ln in out_d.splitlines() if ln.startswith("PARTS_JSON=")), None)
        if not ok_d or not line_d:
            raise RuntimeError("dump_parts failed during rig pre-clean")
        dumped_parts = json.loads(line_d[len("PARTS_JSON="):])

        ok_w, out_w = C.run_blender("detect_rig_widgets.py", [blend], capture=True, timeout=600)
        out_w = out_w or ""
        line_w = next((ln for ln in out_w.splitlines() if ln.startswith("WIDGETS_JSON=")), None)
        if not ok_w or not line_w:
            raise RuntimeError("detect_rig_widgets failed")
        widgets = set(json.loads(line_w[len("WIDGETS_JSON="):]))

        w_dumped = [p for p in dumped_parts if p["name"] in widgets or p["name"].startswith("WGT")]
        keep_dumped = [p for p in dumped_parts if p["name"] not in widgets and not p["name"].startswith("WGT")]

        if len(keep_dumped) < 2:
            if w_dumped or widgets:
                reason = (
                    f"rig_only: {len(keep_dumped)} geometric parts remaining "
                    f"after removing {len(w_dumped)} rig widgets"
                )
                return _exclude_task(aid, td, m, mpath, "rig_only", reason, len(keep_dumped))
            reason = f"single_mesh: {len(keep_dumped)} geometric parts (<2 required)"
            return _exclude_task(aid, td, m, mpath, "single_mesh", reason, len(keep_dumped))

        kept_raw = {p["name"] for p in keep_dumped}
        remove_targets = sorted((widgets | {p["name"] for p in w_dumped}) - kept_raw)
        if not w_dumped and not remove_targets:
            m["rig_precleaned"] = True
            C.save_json(m, mpath)
            return "no_widgets"

        removed_objs = _remove_blend_objects(aid, td, blend, remove_targets)
        for rel in (
            ("views",),
            ("parts",),
            ("parts_labeled",),
            ("work", "parts", "iso"),
            ("work", "parts", "ctx"),
        ):
            d = os.path.join(td, *rel)
            if os.path.isdir(d):
                shutil.rmtree(d)
        for rel_f in (("work", "parts", "parts_meta.json"), ("work", "parts", "candidate_names.json")):
            fp = os.path.join(td, *rel_f)
            if os.path.isfile(fp):
                os.remove(fp)
        m.pop("candidate_names_ready", None)
        m["rig_widgets_removed"] = len(w_dumped) or len(removed_objs)
        m["rig_precleaned"] = True
        C.save_json(m, mpath)
        return f"removed {len(w_dumped) or len(removed_objs)}/{len(dumped_parts)}"

    # 分支二：已写入 m["parts"] 的任务（兼容命名后审计清理与增量修复）
    if m.get("rig_fixed"):
        return "skip:done"
    if not os.path.exists(blend):
        return "skip:not_ready"

    ok, out = C.run_blender("detect_rig_widgets.py", [blend], capture=True, timeout=600)
    out = out or ""
    line = next((ln for ln in out.splitlines() if ln.startswith("WIDGETS_JSON=")), None)
    if not ok or not line:
        raise RuntimeError("detect_rig_widgets failed")
    widgets = set(json.loads(line[len("WIDGETS_JSON="):]))

    parts = m.get("parts") or []
    wparts = [p for p in parts if _is_widget_part(p, widgets)]
    wnames = {p["name"] for p in wparts}
    wsrcs = {p["source_name"] for p in wparts}
    keep = [p for p in parts if p["name"] not in wnames]

    if len(keep) < 2:
        if wparts:
            reason = f"rig_only: {len(keep)} geometric parts remaining after removing {len(wparts)} rig widgets"
            return _exclude_task(aid, td, m, mpath, "rig_only", reason, len(keep))
        reason = f"single_mesh: {len(keep)} geometric parts (<2 required)"
        return _exclude_task(aid, td, m, mpath, "single_mesh", reason, len(keep))

    kept_names = {p["name"] for p in keep}
    remove_targets = sorted((wnames | wsrcs | widgets) - kept_names)
    if not wparts and not remove_targets:
        m["rig_fixed"] = True
        C.save_json(m, mpath)
        return "no_widgets"

    removed_objs = []
    if remove_targets:
        removed_objs = _remove_blend_objects(aid, td, blend, remove_targets)

    m["parts"] = keep
    m["n_parts"] = len(keep)
    m["rig_widgets_removed"] = len(wparts)
    m["rig_fixed"] = True

    pm_existing = C.load_json(os.path.join(td, "work", "parts", "parts_meta.json"), {}) or {}
    for name in (wnames | wsrcs | widgets | set(removed_objs)) - kept_names:
        iso_file, _ = C.part_render_paths(os.path.join(td, "work", "parts"), name, pm_existing)
        if os.path.isfile(iso_file):
            os.remove(iso_file)

    ren_path = os.path.join(td, "work", "parts", "renames.json")
    ren = C.load_json(ren_path, None)
    if isinstance(ren, dict):
        kept_srcs = {p["source_name"] for p in keep}
        ren = {k: v for k, v in ren.items() if k in kept_srcs and v in kept_names}
        C.save_json(ren, ren_path)

    if wparts or removed_objs:
        for d in (
            os.path.join(td, "views"),
            os.path.join(td, "work", "parts", "ctx"),
            os.path.join(td, "parts"),
            os.path.join(td, "parts_labeled"),
        ):
            if os.path.isdir(d):
                shutil.rmtree(d)
        pm_path = os.path.join(td, "work", "parts", "parts_meta.json")
        if os.path.isfile(pm_path):
            os.remove(pm_path)
        m.pop("stage2", None)

    C.save_json(m, mpath)
    return f"removed {len(wparts)}/{len(wparts) + len(keep)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"fix_rig_widgets: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    n_fix = n_excl = n_none = n_err = 0
    for it, s, v in results:
        if s != "ok":
            n_err += 1
            C.log(f"  ERR {it[:8]} {v[:140]}")
        elif str(v).startswith("removed"):
            n_fix += 1
        elif str(v).startswith("excluded"):
            n_excl += 1
        else:
            n_none += 1
    C.log(f"fix_rig_widgets done: fixed={n_fix} excluded={n_excl} no_widgets/skip={n_none} err={n_err}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
