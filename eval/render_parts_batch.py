#!/usr/bin/env python3
"""Render isolated per-part views for evaluated outputs containing scores.json."""
import argparse
import glob
import hashlib
import json
from multiprocessing import Pool
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "eval", "blender", "render_part_iso.py")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def render_job(arg):
    rd, size, spp = arg
    blend = os.path.join(rd, "output.blend")
    if not os.path.isfile(blend):
        return rd, "no_blend"
    blend_sha = _sha256_file(blend)

    outdir = os.path.join(rd, "parts")
    meta_path = os.path.join(outdir, ".render_meta.json")
    if os.path.isdir(outdir) and os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as mf:
                meta = json.load(mf)
            if (isinstance(meta, dict)
                    and meta.get("blend_sha256") == blend_sha
                    and any(f.endswith(".png") for f in os.listdir(outdir))):
                return rd, "skip"
        except (OSError, ValueError):
            pass

    tmp_dir = f"{outdir}.tmp.{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        p = subprocess.run(
            ["blender", "-b", "--factory-startup", "-noaudio",
             "--python-exit-code", "1", "--python", SCRIPT, "--", blend, tmp_dir,
             "--size", str(size), "--spp", str(spp)],
            timeout=1800, capture_output=True, text=True)
        n = len([f for f in os.listdir(tmp_dir) if f.endswith(".png")]) if os.path.isdir(tmp_dir) else 0
        if p.returncode != 0 or n == 0:
            return rd, "fail:" + (p.stdout + p.stderr)[-200:]

        with open(os.path.join(tmp_dir, ".render_meta.json"), "w", encoding="utf-8") as mf:
            json.dump({"blend_sha256": blend_sha, "n_parts": n}, mf, ensure_ascii=False)

        prev_dir = f"{outdir}.prev.{os.getpid()}"
        shutil.rmtree(prev_dir, ignore_errors=True)
        if os.path.exists(outdir):
            os.replace(outdir, prev_dir)
        try:
            os.replace(tmp_dir, outdir)
        finally:
            shutil.rmtree(prev_dir, ignore_errors=True)
        return rd, f"ok n={n}"
    except subprocess.TimeoutExpired:
        return rd, "timeout"
    except OSError as exc:
        return rd, "fail:" + str(exc)[:200]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _collect_scored_dirs(runs_root):
    if not os.path.isdir(runs_root):
        return []
    leaf_3 = set()
    targets = set()
    for f in sorted(glob.glob(os.path.join(runs_root, "*", "*", "*", "scores.json"))):
        rd = os.path.dirname(f)
        segs = os.path.relpath(rd, runs_root).split(os.sep)
        if len(segs) == 3 and segs[-1] in ("A1", "A2") and not any(s.startswith("workspace") for s in segs):
            leaf_3.add(rd)
            targets.add(rd)
    for f in sorted(glob.glob(os.path.join(runs_root, "*", "*", "*", "*", "scores.json"))):
        rd = os.path.dirname(f)
        if os.path.dirname(rd) in leaf_3:
            continue
        segs = os.path.relpath(rd, runs_root).split(os.sep)
        if len(segs) == 4 and segs[-1] in ("A1", "A2") and not any(s.startswith("workspace") for s in segs):
            targets.add(rd)
    return sorted(targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs", help="Root directory containing evaluated runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--spp", type=int, default=32)
    args = ap.parse_args()

    if os.path.isabs(args.runs_root):
        runs_root = args.runs_root
    elif os.path.exists(args.runs_root):
        runs_root = os.path.abspath(args.runs_root)
    else:
        runs_root = os.path.join(ROOT, args.runs_root)

    targets = _collect_scored_dirs(runs_root)
    print(f"Found {len(targets)} evaluated outputs for part rendering", flush=True)
    with Pool(args.workers) as pool:
        for i, (rd, s) in enumerate(pool.imap_unordered(
                render_job, [(t, args.size, args.spp) for t in targets]), 1):
            if i % 20 == 0 or not s.startswith(("ok", "skip")):
                print(f"[{i}/{len(targets)}] {s} {rd[-60:]}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
