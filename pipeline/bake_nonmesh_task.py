#!/usr/bin/env python3
"""非网格可渲染对象烘焙与命名：将场景中具有实体几何的 CURVE/SURFACE/META/FONT
转换为 MESH，渲染新增部件特写与定位图；优先读取 verified_names.json 写回人工核验名称
（若未提供且未传 --allow-unverified，则导出候选名至 candidate_names.json 并将 names_verified
置为 False 等待人工确认）；写回成功后将新增部件映射合并进 work/parts/renames.json，并仅清理
parts/、parts_labeled/、views/ 与 work/parts/{iso,ctx,parts_meta.json}，保留 renames.json
与 candidate_names.json。
用法: python3 bake_nonmesh_task.py --ids <id文件> [--workers 2] [--vlm-workers 16] [--allow-unverified]
"""
import argparse
import json
import os
import shutil
import sys

import common as C
import s1c_name_parts

PROMPT = """这是一个 3D 物体「{name}」（共 {n} 个部件）。
图1：其中一个部件的孤立渲染（内部名 `{part}`）。
图2：该部件在整体中的位置（它保持原色，其余部件半透明）。
请判断这个部件是什么（结合形状/材质/位置），只返回一个简短英文 snake_case 语义名
（如 cable / hose / label_plate / trim / hair_strand），不要解释；
同类多个之一时加 left/right/front/rear/top/bottom 等区分词。"""


def do_one(aid, vlm_workers=16, apply_verified=False, allow_unverified=False):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    if m.get("nonmesh_baked"):
        return "skip:done"
    blend = os.path.join(td, "asset.blend")
    if not (m.get("parts") and os.path.exists(blend)):
        return "skip:not_ready"

    verified = s1c_name_parts._load_verified_names(td)
    if apply_verified and verified is None:
        raise FileNotFoundError(f"Missing verified_names.json in {td}")

    pending_prev = list(m.get("pending_baked_parts") or [])
    ok, out = C.run_blender(
        "bake_nonmesh.py",
        [blend],
        capture=True,
        log_path=os.path.join(C.ROOT, "logs", f"bake_{aid[:8]}.log"),
    )
    out = out or ""
    if not ok or "BAKED_JSON=" not in out:
        raise RuntimeError(f"bake_nonmesh failed: {out[-200:]}")
    line = next(ln for ln in out.splitlines() if ln.startswith("BAKED_JSON="))
    newly_baked = json.loads(line[len("BAKED_JSON="):])
    baked = list(dict.fromkeys(pending_prev + list(newly_baked)))
    if not baked:
        m["nonmesh_baked"] = True
        C.save_json(m, mpath)
        return "no_targets"

    wd = os.path.join(td, "work", "parts")
    os.makedirs(wd, exist_ok=True)
    if apply_verified:
        missing_v = [p for p in baked if p not in verified]
        if missing_v:
            raise ValueError(f"verified_names.json missing entries for baked parts: {missing_v}")
    cand_path = os.path.join(wd, "candidate_names.json")
    candidates = C.load_json(cand_path, {}) or {}
    if not isinstance(candidates, dict):
        candidates = {}

    need_vlm = [
        pname for pname in baked
        if not (verified and pname in verified) and pname not in candidates
    ]
    parts_meta = C.load_json(os.path.join(wd, "parts_meta.json"), {}) or {}
    need_render = [
        pname for pname in (need_vlm or baked)
        if not C.has_valid_part_renders(wd, pname, parts_meta)
    ]
    if need_vlm and need_render:
        ok, tail = C.run_blender(
            "render_parts.py",
            [blend, wd, "--alpha", "0.3", "--resolution", "1024", "--only", ",".join(need_render)],
            log_path=os.path.join(C.ROOT, "logs", f"bake_parts_{aid[:8]}.log"),
        )
        if not ok:
            raise RuntimeError(f"render_parts failed: {tail[-200:]}")
        parts_meta = C.load_json(os.path.join(wd, "parts_meta.json"), {}) or {}
        still_missing = [pname for pname in need_vlm if not C.has_valid_part_renders(wd, pname, parts_meta)]
        if still_missing:
            raise FileNotFoundError(
                f"Missing or empty iso/ctx renders for baked parts {still_missing} in {wd}"
            )
    elif not need_vlm and need_render and not (verified is not None and all(p in verified for p in baked)):
        ok, tail = C.run_blender(
            "render_parts.py",
            [blend, wd, "--alpha", "0.3", "--resolution", "1024", "--only", ",".join(need_render)],
            log_path=os.path.join(C.ROOT, "logs", f"bake_parts_{aid[:8]}.log"),
        )
        if not ok:
            raise RuntimeError(f"render_parts failed: {tail[-200:]}")
        parts_meta = C.load_json(os.path.join(wd, "parts_meta.json"), {}) or {}

    if need_vlm:
        def name_one(pname):
            iso, ctx = C.part_render_paths(wd, pname, parts_meta)
            for img_p in (iso, ctx):
                if not (os.path.isfile(img_p) and os.path.getsize(img_p) > 0):
                    raise FileNotFoundError(f"Missing or empty baked part render for {pname!r}: {img_p}")
            txt = C.vlm_ask(
                PROMPT.format(name=m.get("name", ""), n=m.get("n_parts", 0) + len(baked), part=pname),
                [iso, ctx],
                max_tokens=64000,
            )
            return s1c_name_parts._sanitize_name(txt, part_id=pname)

        results = C.run_pool(need_vlm, name_one, workers=vlm_workers)
        res = {p: (s, v) for p, s, v in results}
        failures = [
            (p, res.get(p, ("err", "missing"))[1])
            for p in need_vlm
            if res.get(p, ("err", None))[0] != "ok"
        ]
        if failures:
            raise RuntimeError(f"Failed to name baked parts: {failures[:5]}")
        used_cand = (
            {p["name"] for p in m["parts"]}
            | set(candidates.values())
            | (set(verified.values()) if verified else set())
        )
        for pname in need_vlm:
            base = res[pname][1]
            cand = base
            k = 2
            while cand in used_cand:
                cand = f"{base}_{k}"
                k += 1
            used_cand.add(cand)
            candidates[pname] = cand
        C.save_json(candidates, cand_path)

    all_baked_verified = verified is not None and all(pname in verified for pname in baked)
    if not all_baked_verified and not allow_unverified:
        m["candidate_names_ready"] = True
        m["names_verified"] = False
        m["pending_baked_parts"] = baked
        C.save_json(m, mpath)
        return "pending_verification"

    used = {p["name"] for p in m["parts"]}
    renames = {}
    for pname in baked:
        if verified and pname in verified:
            sem = s1c_name_parts._normalize_verified_name(verified[pname], part_id=pname)
            if sem in used:
                raise ValueError(f"Duplicate verified name {sem!r} for baked part {pname!r}")
        else:
            base = s1c_name_parts._sanitize_name(candidates[pname], part_id=pname)
            sem = base
            k = 2
            while sem in used:
                sem = f"{base}_{k}"
                k += 1
        used.add(sem)
        renames[pname] = sem

    rpath = os.path.join(wd, "renames_nonmesh.json")
    applied = C.apply_renames(
        blend,
        renames,
        rpath,
        log_path=os.path.join(C.ROOT, "logs", f"bake_ren_{aid[:8]}.log"),
    )

    main_ren_path = os.path.join(wd, "renames.json")
    main_ren = C.load_json(main_ren_path, {}) or {}
    main_ren.update(applied)
    C.save_json(main_ren, main_ren_path)

    ok, out = C.run_blender("dump_parts.py", [blend], capture=True)
    out = out or ""
    if not ok or "PARTS_JSON=" not in out:
        raise RuntimeError(f"dump_parts failed: {out[-200:]}")
    line = next(ln for ln in out.splitlines() if ln.startswith("PARTS_JSON="))
    dims_map = {p["name"]: p for p in json.loads(line[len("PARTS_JSON="):])}
    for pname in baked:
        sem = applied[pname]
        info = dims_map.get(sem, {})
        m["parts"].append({
            "name": sem,
            "source_name": pname,
            "renamed": True,
            "baked_from_nonmesh": True,
            "dims": info.get("dims", []),
            "materials": info.get("materials", []),
        })
    m["n_parts"] = len(m["parts"])
    m["nonmesh_baked"] = True
    m["nonmesh_baked_count"] = len(baked)
    m.pop("pending_baked_parts", None)
    m["names_verified"] = bool(
        verified is not None
        and all(
            p["source_name"] in verified or p["name"] in verified
            for p in m["parts"]
        )
    )

    for target in (
        os.path.join(td, "parts"),
        os.path.join(td, "parts_labeled"),
        os.path.join(td, "views"),
        os.path.join(wd, "iso"),
        os.path.join(wd, "ctx"),
        os.path.join(wd, "parts_meta.json"),
        os.path.join(wd, "parts_meta_full.json"),
    ):
        if os.path.isdir(target):
            shutil.rmtree(target)
        elif os.path.isfile(target):
            os.remove(target)
    m.pop("stage2", None)
    C.save_json(m, mpath)
    return f"baked {len(baked)} named {len(applied)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--vlm-workers", type=int, default=16)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply-verified", action="store_true",
                      help="要求存在 verified_names.json 并写回烘焙部件名称")
    mode.add_argument("--allow-unverified", action="store_true",
                      help="仅用于自动化干跑测试：未提供 verified_names.json 时直接写回候选名称")
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"bake_nonmesh_task: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(
        ids,
        lambda i: do_one(
            i,
            args.vlm_workers,
            apply_verified=args.apply_verified,
            allow_unverified=args.allow_unverified,
        ),
        workers=args.workers,
    )
    n_ok = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("baked"))
    n_pending = sum(1 for _, s, v in results if s == "ok" and v == "pending_verification")
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith(("skip", "no_")))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"bake_nonmesh_task done: baked={n_ok} pending_verification={n_pending} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:140]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
