#!/usr/bin/env python3
"""阶段 2：题目参考视图渲染与部件图合成。
2a: 标准位姿三视图（front/side/top）→ views/
2b: 每个部件的局部参考图 = 特写大图 + 右下角整体上下文定位小图（红框标出该部件位置）。
查找部件 iso/ctx 源图时优先匹配当前语义名 p["name"]，不存在时回退匹配安全化后的 p["source_name"]；
若任一声明部件缺少非空源图则显式抛出 FileNotFoundError。
用法: python3 s2_render.py --ids <id文件> [--workers 2]
产物: data/tasks/<id>/views/{front,side,top}.png, parts/<语义名>.png
幂等：views/ 与 parts/ 全部齐全有效的任务直接返回 skip:done。
"""
import argparse
import os
import sys

import common as C

INSET_FRAC = 0.35
RED = (220, 40, 40)


def _find_part_render_key(wd, p, parts_meta):
    sem = p["name"]
    src = p.get("source_name") or sem
    for key in (sem, src):
        if C.has_valid_part_renders(wd, key, parts_meta):
            return key
    return None


def compose_part_images(aid, m):
    """合成部件特写与红框上下文定位小图 → parts/<语义名>.png。"""
    from PIL import Image, ImageDraw

    td = C.task_dir(aid)
    wd = os.path.join(td, "work", "parts")
    parts_meta = C.load_json(os.path.join(wd, "parts_meta.json"), {}) or {}
    out_dir = os.path.join(td, "parts")

    resolved = []
    for p in m["parts"]:
        sem = p["name"]
        src = p.get("source_name") or sem
        out_p = os.path.join(out_dir, f"{sem}.png")
        if os.path.isfile(out_p) and os.path.getsize(out_p) > 0:
            resolved.append((sem, src, None, out_p))
            continue
        key = _find_part_render_key(wd, p, parts_meta)
        if key is None:
            raise FileNotFoundError(
                f"Missing iso/ctx render for part {sem!r} (source {src!r}) in {wd}"
            )
        resolved.append((sem, src, key, out_p))

    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for sem, src, key, out_p in resolved:
        if key is None:
            n += 1
            continue
        iso_p, ctx_p = C.part_render_paths(wd, key, parts_meta)
        iso = Image.open(iso_p).convert("RGBA")
        ctx = Image.open(ctx_p).convert("RGB")
        bbox = (
            (parts_meta.get(key) or {}).get("ctx_bbox")
            or (parts_meta.get(sem) or {}).get("ctx_bbox")
            or (parts_meta.get(src) or {}).get("ctx_bbox")
        )
        ctx_draw = ctx.copy()
        if bbox:
            w, h = ctx_draw.size
            x0, y0, x1, y1 = bbox
            d = ImageDraw.Draw(ctx_draw)
            d.rectangle([x0 * w, (1 - y1) * h, x1 * w, (1 - y0) * h],
                        outline=RED, width=max(3, w // 300))
        iw = int(iso.width * INSET_FRAC)
        inset = ctx_draw.resize((iw, int(iw * ctx_draw.height / ctx_draw.width)))
        canvas = Image.new("RGB", iso.size, (245, 245, 245))
        canvas.paste(iso, (0, 0), iso)
        canvas.paste(inset, (iso.width - iw - 12, iso.height - inset.height - 12))
        canvas.save(out_p)
        n += 1
    return n


def do_one(aid):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    parts = m.get("parts") or []
    if not parts:
        return "skip:not_named"

    views_dir = os.path.join(td, "views")
    views = [os.path.join(views_dir, f"{v}.png") for v in ("front", "side", "top")]
    parts_dir = os.path.join(td, "parts")
    part_outs = [os.path.join(parts_dir, f"{p['name']}.png") for p in parts]

    views_ready = all(os.path.isfile(v) and os.path.getsize(v) > 0 for v in views)
    parts_ready = all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in part_outs)
    if views_ready and parts_ready:
        return "skip:done"

    blend = os.path.join(td, "asset.blend")
    if not views_ready:
        ok, tail = C.run_blender(
            "render_views.py",
            [blend, views_dir, "--mode", "three", "--resolution", "1024"],
            log_path=os.path.join(C.ROOT, "logs", f"s2_{aid}.log"))
        if not ok:
            raise RuntimeError(f"render_views(three) failed: {tail[-300:]}")

    wd = os.path.join(td, "work", "parts")
    parts_meta = C.load_json(os.path.join(wd, "parts_meta.json"), {}) or {}
    need_part_renders = any(
        not (os.path.isfile(os.path.join(parts_dir, f"{p['name']}.png"))
             and os.path.getsize(os.path.join(parts_dir, f"{p['name']}.png")) > 0)
        and _find_part_render_key(wd, p, parts_meta) is None
        for p in parts
    )
    if need_part_renders and os.path.isfile(blend):
        ok, tail = C.run_blender(
            "render_parts.py",
            [blend, wd, "--alpha", "0.3", "--resolution", "1024"],
            log_path=os.path.join(C.ROOT, "logs", f"s2_parts_{aid}.log"),
        )
        if not ok:
            raise RuntimeError(f"render_parts failed: {tail[-300:]}")

    n = compose_part_images(aid, m)
    m["stage2"] = {"views": 3, "part_images": n}
    C.save_json(m, mpath)
    return f"views=3 parts={n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"s2: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, do_one, workers=args.workers)
    n_ok = sum(1 for _, s, v in results if s == "ok" and not str(v).startswith("skip"))
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("skip"))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"s2 done: rendered={n_ok} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:160]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
