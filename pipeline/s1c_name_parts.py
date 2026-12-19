#!/usr/bin/env python3
"""阶段 1c：部件语义命名与人工核验写回。
逐部件渲染孤立特写（iso）与整体上下文定位图（ctx），由 VLM 生成候选 snake_case 语义名称。
默认要求经人工核验后才写回场景：若任务目录下尚未提供 verified_names.json，仅导出
work/parts/candidate_names.json 供人工审查并返回 pending_verification（不修改 asset.blend）；
当提供 verified_names.json（或显式传入 --apply-verified）时，通过两阶段无碰撞改名写回
asset.blend，同步重命名 work/parts/{iso,ctx,parts_meta.json} 并校验与 meta.json 一一对应，
同时维护 work/parts/renames.json 始终为 {原始 source_name: 最终语义名}。
--allow-unverified 仅用于自动化干跑测试。
用法:
  python3 s1c_name_parts.py --ids <id文件> [--workers 2] [--vlm-workers 16]
  python3 s1c_name_parts.py --ids <id文件> --export-candidates-only
  python3 s1c_name_parts.py --ids <id文件> --apply-verified
"""
import argparse
import json
import os
import re
import shutil
import sys

import common as C

PROMPT = """这是一个 3D 物体「{name}」（共 {n} 个部件）。
图1：其中一个部件的孤立渲染（内部名 `{part}`）。
图2：该部件在整体中的位置（它保持原色，其余部件半透明）。
请判断这个部件是什么（结合形状/材质/位置），只返回一个简短英文 snake_case 语义名
（如 seat_cushion / rear_left_leg / blade / handle），不要解释；
同类多个之一时加 left/right/front/rear/top/bottom 等区分词。"""


def _sanitize_name(raw, part_id=""):
    """规范化 VLM 单标识符输出并校验非空 ASCII 标识符。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Empty semantic name for part {part_id!r}")
    token = raw.strip().split()[0].strip("`.,\"'").lower()
    name = re.sub(r"[^a-z0-9_]+", "_", token).strip("_")
    name = re.sub(r"_+", "_", name)
    if not name or name in (".", "..") or not re.search(r"[a-z]", name):
        raise ValueError(f"Invalid semantic name {raw!r} for part {part_id!r}")
    return name


def _normalize_verified_name(raw, part_id=""):
    """规范化人工核验名称：保留首行完整多词字符串，将连续空白与连字符规约为单下划线。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Empty verified semantic name for part {part_id!r}")
    first_line = raw.strip().splitlines()[0].strip().strip("`.,\"'").lower()
    collapsed = re.sub(r"[\s\-]+", "_", first_line)
    name = re.sub(r"[^a-z0-9_]+", "_", collapsed).strip("_")
    name = re.sub(r"_+", "_", name)
    if not name or name in (".", "..") or not re.search(r"[a-z]", name):
        raise ValueError(f"Invalid verified semantic name {raw!r} for part {part_id!r}")
    return name


def _load_verified_names(td):
    """读取任务目录下的 verified_names.json（若存在），返回校验后的 {源名或旧名: 人工核验名}。"""
    vpath = os.path.join(td, "verified_names.json")
    if not os.path.exists(vpath):
        return None
    raw = C.load_json(vpath, {})
    if isinstance(raw, dict) and isinstance(raw.get("renames"), dict):
        raw = raw["renames"]
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"verified_names.json must be a non-empty JSON object: {vpath}")
    verified = {}
    seen_targets = set()
    for src_name, sem_name in raw.items():
        clean = _normalize_verified_name(sem_name, part_id=src_name)
        if clean in seen_targets:
            raise ValueError(f"Duplicate verified semantic name {clean!r} in {vpath}")
        seen_targets.add(clean)
        verified[src_name] = clean
    return verified


def _ensure_part_renders(aid, blend, wd, part_names):
    """确保所有目标部件的 iso 与 ctx 渲染图均存在且字节数 > 0；缺失时触发 render_parts.py 并二次校验。"""
    meta_p = os.path.join(wd, "parts_meta.json")
    parts_meta = C.load_json(meta_p, {}) or {}
    missing = [n for n in part_names if not C.has_valid_part_renders(wd, n, parts_meta)]
    if missing:
        ok, tail = C.run_blender(
            "render_parts.py",
            [blend, wd, "--alpha", "0.3", "--resolution", "1024"],
            log_path=os.path.join(C.ROOT, "logs", f"s1c_{aid}.log"),
        )
        if not ok:
            raise RuntimeError(f"render_parts failed: {tail[-300:]}")
        parts_meta = C.load_json(meta_p, {}) or {}
        still_missing = [n for n in part_names if not C.has_valid_part_renders(wd, n, parts_meta)]
        if still_missing:
            raise FileNotFoundError(
                f"Missing or empty iso/ctx renders for parts {still_missing} in {wd}"
            )
    return parts_meta


def semantic_names(m, parts, wd, vlm_workers):
    """VLM 逐部件生成唯一候选语义名；强制校验 iso/ctx 双图非空，任一部件失败或空名均抛出异常。"""
    parts_meta = C.load_json(os.path.join(wd, "parts_meta.json"), {}) or {}

    def name_one(p):
        iso, ctx = C.part_render_paths(wd, p["name"], parts_meta)
        for img_p in (iso, ctx):
            if not (os.path.isfile(img_p) and os.path.getsize(img_p) > 0):
                raise FileNotFoundError(f"Missing or empty part render for {p['name']!r}: {img_p}")
        txt = C.vlm_ask(
            PROMPT.format(name=m.get("name", ""), n=len(parts), part=p["name"]),
            [iso, ctx],
            max_tokens=64000,
        )
        return _sanitize_name(txt, part_id=p["name"])

    results = C.run_pool(parts, name_one, workers=vlm_workers)
    res_map = {p["name"]: (s, v) for p, s, v in results}
    failures = []
    used = set()
    renames = {}
    for p in parts:
        s, new = res_map.get(p["name"], ("err", "missing result"))
        if s != "ok" or not new:
            failures.append((p["name"], new))
            continue
        base = _sanitize_name(new, part_id=p["name"])
        candidate = base
        k = 2
        while candidate in used:
            candidate = f"{base}_{k}"
            k += 1
        used.add(candidate)
        renames[p["name"]] = candidate
    if failures:
        raise RuntimeError(f"Failed to name {len(failures)} part(s): {failures[:5]}")
    return renames


def _invalidate_part_outputs(td, m):
    for sub in ("parts", "parts_labeled"):
        p = os.path.join(td, sub)
        if os.path.isdir(p):
            shutil.rmtree(p)
    m.pop("stage2", None)


def do_one(
    aid,
    vlm_workers=16,
    export_candidates_only=False,
    apply_verified=False,
    allow_unverified=False,
):
    if C.is_excluded(aid):
        return "skip:excluded"
    td = C.task_dir(aid)
    mpath = os.path.join(td, "meta.json")
    m = C.load_json(mpath, {})
    ori = m.get("orientation")
    if not (isinstance(ori, dict) and ori.get("done") is True):
        return "skip:not_oriented"
    if m.get("pending_baked_parts"):
        raise RuntimeError("pending_baked_parts present; run bake_nonmesh_task.py --apply-verified first")

    verified = _load_verified_names(td)
    if apply_verified and verified is None:
        raise FileNotFoundError(f"Missing verified_names.json in {td}")

    # 已改名场景再次应用或补齐人工核验名称：增量映射写入 rename_step.json，
    # 同步两阶段更新 work/parts/{iso,ctx,parts_meta.json}，并维护 renames.json 为 {原始 source_name: 最终核验名}
    if m.get("parts") and (apply_verified or (verified is not None and m.get("names_verified") is not True)):
        blend = os.path.join(td, "asset.blend")
        wd = os.path.join(td, "work", "parts")
        os.makedirs(wd, exist_ok=True)
        missing_v = [
            p["source_name"] for p in m["parts"]
            if p["source_name"] not in verified and p["name"] not in verified
        ]
        if missing_v:
            raise ValueError(f"verified_names.json missing entries for parts: {missing_v}")
        cur_to_new = {}
        used = set()
        for p in m["parts"]:
            src, cur = p["source_name"], p["name"]
            target = verified.get(src) if src in verified else verified[cur]
            target = _normalize_verified_name(target, part_id=src)
            if target in used:
                raise ValueError(f"Duplicate verified name {target!r} on {aid}")
            used.add(target)
            cur_to_new[cur] = target
        step_path = os.path.join(wd, "rename_step.json")
        applied_step = C.apply_renames(
            blend,
            cur_to_new,
            step_path,
            log_path=os.path.join(C.ROOT, "logs", f"s1c_apply_{aid}.log"),
        )
        C.sync_work_parts_renames(wd, applied_step)
        for p in m["parts"]:
            p["name"] = applied_step[p["name"]]
            p["renamed"] = True
        full_renames = {p["source_name"]: p["name"] for p in m["parts"]}
        C.save_json(full_renames, os.path.join(wd, "renames.json"))
        m["names_verified"] = True
        _invalidate_part_outputs(td, m)
        C.save_json(m, mpath)
        return f"verified {len(applied_step)}/{len(m['parts'])}"

    if m.get("parts"):
        return "skip:done"

    blend = os.path.join(td, "asset.blend")
    ok, out = C.run_blender("dump_parts.py", [blend], capture=True)
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("PARTS_JSON=")), None)
    if not ok or not line:
        raise RuntimeError("dump_parts failed")
    parts = json.loads(line[len("PARTS_JSON="):])
    if len(parts) < 2:
        m["excluded"] = f"single_mesh: {len(parts)} geometric parts (<2 required)"
        C.save_json(m, mpath)
        dst_dir = os.path.join(C.ROOT, "data", "excluded", "single_mesh")
        os.makedirs(dst_dir, exist_ok=True)
        dst_task = os.path.join(dst_dir, aid)
        if os.path.exists(dst_task):
            shutil.rmtree(dst_task)
        shutil.move(td, dst_task)
        return f"skip:excluded({len(parts)})"

    wd = os.path.join(td, "work", "parts")
    part_names = [p["name"] for p in parts]
    meta_p = os.path.join(wd, "parts_meta.json")
    if not os.path.exists(meta_p):
        ok, tail = C.run_blender(
            "render_parts.py",
            [blend, wd, "--alpha", "0.3", "--resolution", "1024"],
            log_path=os.path.join(C.ROOT, "logs", f"s1c_{aid}.log"),
        )
        if not ok:
            raise RuntimeError(f"render_parts failed: {tail[-300:]}")

    cand_path = os.path.join(wd, "candidate_names.json")
    candidates = C.load_json(cand_path, None)
    have_all_candidates = isinstance(candidates, dict) and all(n in candidates for n in part_names)

    if export_candidates_only:
        if not have_all_candidates:
            _ensure_part_renders(aid, blend, wd, part_names)
            candidates = semantic_names(m, parts, wd, vlm_workers)
            C.save_json(candidates, cand_path)
        m["candidate_names_ready"] = True
        C.save_json(m, mpath)
        return f"candidates {len(candidates)}"

    if verified is None and not allow_unverified:
        if not have_all_candidates:
            _ensure_part_renders(aid, blend, wd, part_names)
            candidates = semantic_names(m, parts, wd, vlm_workers)
            C.save_json(candidates, cand_path)
        m["candidate_names_ready"] = True
        C.save_json(m, mpath)
        return "pending_verification"

    if verified is not None:
        missing = [n for n in part_names if n not in verified]
        if missing:
            raise ValueError(f"verified_names.json missing entries for parts: {missing}")
        renames = {n: _normalize_verified_name(verified[n], part_id=n) for n in part_names}
        if len(set(renames.values())) != len(part_names):
            raise ValueError(f"Duplicate target names in verified_names.json for {aid}")
    else:
        if not have_all_candidates:
            _ensure_part_renders(aid, blend, wd, part_names)
            candidates = semantic_names(m, parts, wd, vlm_workers)
            C.save_json(candidates, cand_path)
        used = set()
        renames = {}
        for n in part_names:
            base = _sanitize_name(candidates[n], part_id=n)
            cand = base
            k = 2
            while cand in used:
                cand = f"{base}_{k}"
                k += 1
            used.add(cand)
            renames[n] = cand

    rpath = os.path.join(wd, "renames.json")
    applied = C.apply_renames(
        blend,
        renames,
        rpath,
        log_path=os.path.join(C.ROOT, "logs", f"s1c_apply_{aid}.log"),
    )
    C.sync_work_parts_renames(wd, applied)

    m["parts"] = [
        {
            "name": applied[p["name"]],
            "source_name": p["name"],
            "renamed": True,
            "dims": p["dims"],
            "materials": p["materials"],
        }
        for p in parts
    ]
    m["n_parts"] = len(parts)
    m["names_verified"] = verified is not None
    C.save_json(m, mpath)
    return f"named {len(applied)}/{len(parts)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=2, help="并行资产数（每资产一次渲染会话）")
    ap.add_argument("--vlm-workers", type=int, default=16, help="单资产内部件命名并发数")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--export-candidates-only", action="store_true",
                      help="仅生成候选语义名供人工核验，不改写 asset.blend")
    mode.add_argument("--apply-verified", action="store_true",
                      help="要求存在 verified_names.json 并将人工核验名称写回场景与 meta.json")
    mode.add_argument("--allow-unverified", action="store_true",
                      help="仅用于自动化干跑测试：未提供 verified_names.json 时直接写回候选名称")
    args = ap.parse_args()

    ids = C.read_id_file(args.ids)
    C.log(f"s1c: {len(ids)} ids, workers={args.workers}")
    results = C.run_pool(
        ids,
        lambda i: do_one(
            i,
            vlm_workers=args.vlm_workers,
            export_candidates_only=args.export_candidates_only,
            apply_verified=args.apply_verified,
            allow_unverified=args.allow_unverified,
        ),
        workers=args.workers,
    )
    n_ok = sum(1 for _, s, v in results if s == "ok" and str(v).startswith(("named", "verified")))
    n_pending = sum(
        1 for _, s, v in results
        if s == "ok" and (v == "pending_verification" or str(v).startswith("candidates"))
    )
    n_skip = sum(1 for _, s, v in results if s == "ok" and str(v).startswith("skip"))
    n_err = sum(1 for _, s, _ in results if s == "err")
    C.log(f"s1c done: named={n_ok} pending_verification={n_pending} skip={n_skip} err={n_err}")
    for it, s, v in sorted(results, key=lambda r: r[0]):
        if s == "err":
            C.log(f"  ERR {it[:8]} {v[:160]}")
    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
