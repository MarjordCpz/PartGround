#!/usr/bin/env python3
"""Visual Part Guidance 部件图像标注：将 parts/<name>.png 缩放至指定边长，
并在顶部绘制精确语义名称栏，输出 parts_labeled/<name>.png。
在 parts_labeled/.source_hashes.json 中记录每张源图的 SHA-256 与标签参数；
仅当目标 PNG 存在且源图 SHA-256 与标签未发生变化时跳过，源图更新时自动重新生成。
用法: python3 label_parts.py --ids <id文件> [--workers 8] [--cell 384]
"""
import argparse
import hashlib
import os
import sys

import common as C


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one(aid, cell):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    parts_dir = os.path.join(td, "parts")
    out_dir = os.path.join(td, "parts_labeled")
    if not os.path.isdir(parts_dir):
        return "no_parts"
    from PIL import Image, ImageDraw

    m = C.load_json(os.path.join(td, "meta.json"), {})
    names = [p["name"] for p in (m.get("parts") or [])]
    if not names:
        return "no_imgs"
    if len(set(names)) != len(names) or any(
        not isinstance(n, str) or not n or os.path.basename(n) != n or n in (".", "..")
        for n in names
    ):
        raise ValueError("Part names must be unique safe filenames")

    missing = [n for n in names if not os.path.isfile(os.path.join(parts_dir, n + ".png"))]
    if missing:
        raise FileNotFoundError(f"Missing part evidence: {missing}")

    src_digests = {n: _file_sha256(os.path.join(parts_dir, n + ".png")) for n in names}
    hashes_path = os.path.join(out_dir, ".source_hashes.json")
    recorded = C.load_json(hashes_path, {})
    if not isinstance(recorded, dict):
        recorded = {}

    expected_pngs = {n + ".png" for n in names}
    extra_pngs = []
    if os.path.isdir(out_dir):
        extra_pngs = [
            fn for fn in os.listdir(out_dir)
            if fn.endswith(".png") and fn not in expected_pngs
        ]

    def _is_fresh(name):
        dst = os.path.join(out_dir, name + ".png")
        entry = recorded.get(name)
        return (
            os.path.isfile(dst)
            and isinstance(entry, dict)
            and entry.get("sha256") == src_digests[name]
            and entry.get("label") == name
            and entry.get("cell") == cell
        )

    if not extra_pngs and all(_is_fresh(n) for n in names):
        return "skip"

    label_h = max(24, cell // 14)
    os.makedirs(out_dir, exist_ok=True)
    for fn in extra_pngs:
        os.remove(os.path.join(out_dir, fn))

    new_hashes = {}
    for name in names:
        dst_path = os.path.join(out_dir, name + ".png")
        if not _is_fresh(name):
            img = Image.open(os.path.join(parts_dir, name + ".png")).convert("RGB")
            img = img.resize((cell, cell))
            canvas = Image.new("RGB", (cell, cell + label_h), (30, 34, 42))
            canvas.paste(img, (0, label_h))
            d = ImageDraw.Draw(canvas)
            d.text((6, (label_h - 10) // 2), name, fill=(230, 236, 245))
            canvas.save(dst_path)
        new_hashes[name] = {
            "sha256": src_digests[name],
            "label": name,
            "cell": cell,
        }
    C.save_json(new_hashes, hashes_path)
    return f"ok {len(names)}"


def do_one(aid, cell):
    try:
        return build_one(aid, cell)
    except Exception as e:  # noqa: BLE001
        return f"err {e!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cell", type=int, default=384)
    args = ap.parse_args()
    ids = C.read_id_file(args.ids)
    C.log(f"label_parts: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(ids, lambda i: do_one(i, args.cell), workers=args.workers)
    n_ok = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("ok"))
    n_skip = sum(
        1 for _, s, v in results
        if s == "ok" and (v in ("skip", "no_parts", "no_imgs") or str(v).startswith("skip:"))
    )
    n_err = sum(1 for _, s, v in results if s != "ok" or str(v).startswith("err"))
    C.log(f"label_parts done: ok={n_ok} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s != "ok" or str(v).startswith("err"):
            C.log(f"  ERR {it[:8]} {v[:140]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
