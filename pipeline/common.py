#!/usr/bin/env python3
"""数据管线公共层：路径约定、VLM 客户端、Blender 无头调用、安全部件文件名映射、并发池与 JSON 工具。"""
import base64
import glob
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.join(ROOT, "pipeline")
BLENDER_SCRIPTS = os.path.join(PIPELINE_DIR, "blender")
TASKS_DIR = os.path.join(ROOT, "data", "tasks")
CANDIDATES_META = os.path.join(PIPELINE_DIR, "candidates_meta.json")

BLENDER = os.environ.get("BLENDER") or os.environ.get("PARTGROUND_BLENDER") or "blender"


def required_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Set {name} before running this pipeline operation")
    return value


def _parse_bool(val, field="value"):
    """严格校验布尔字段：仅接受真正的 bool 类型，拒绝字符串或空值。"""
    if not isinstance(val, bool):
        raise ValueError(f"Field {field!r} must be a bool, got {type(val).__name__}: {val!r}")
    return val


parse_bool = _parse_bool


def safe_part_filename(part_name, parts_meta=None):
    """获取部件在 work/parts/{iso,ctx}/ 下对应的安全 PNG 文件名（规避对象名含 / 或 \\）。"""
    if isinstance(parts_meta, dict):
        entry = parts_meta.get(part_name)
        if isinstance(entry, dict) and isinstance(entry.get("file"), str) and entry["file"]:
            return os.path.basename(entry["file"])
    stem = re.sub(r"[/\\\x00]+", "_", str(part_name)).strip()
    if not stem or stem in (".", ".."):
        stem = "part"
    return f"{stem}.png"


def part_render_paths(wd, part_name, parts_meta=None):
    """返回部件的 (iso_path, ctx_path)。"""
    fn = safe_part_filename(part_name, parts_meta)
    return os.path.join(wd, "iso", fn), os.path.join(wd, "ctx", fn)


def has_valid_part_renders(wd, part_name, parts_meta=None):
    """校验部件的 iso 与 ctx 两张 PNG 图像均存在且字节大小 > 0。"""
    iso_p, ctx_p = part_render_paths(wd, part_name, parts_meta)
    return (
        os.path.isfile(iso_p)
        and os.path.getsize(iso_p) > 0
        and os.path.isfile(ctx_p)
        and os.path.getsize(ctx_p) > 0
    )


def sync_work_parts_renames(wd, applied_map):
    """两阶段无碰撞同步重命名 work/parts/{iso,ctx}/ 下的 PNG 与 parts_meta.json 键。"""
    if not applied_map or not os.path.isdir(wd):
        return
    pm_path = os.path.join(wd, "parts_meta.json")
    pm = load_json(pm_path, None)
    staged_files = []
    staged_meta = []
    pid = os.getpid()
    tid = threading.get_ident()

    for idx, (old_name, new_name) in enumerate(applied_map.items()):
        old_fn = safe_part_filename(old_name, pm)
        new_fn = safe_part_filename(new_name)
        if old_name != new_name or old_fn != new_fn:
            tmp_fn = f"__pg_tmp_{idx}_{pid}_{tid}__.png"
            for sub in ("iso", "ctx"):
                src_p = os.path.join(wd, sub, old_fn)
                tmp_p = os.path.join(wd, sub, tmp_fn)
                dst_p = os.path.join(wd, sub, new_fn)
                if os.path.isfile(src_p):
                    os.replace(src_p, tmp_p)
                    staged_files.append((tmp_p, dst_p))
        if isinstance(pm, dict) and old_name in pm:
            staged_meta.append((new_name, new_fn, pm.pop(old_name)))

    for tmp_p, dst_p in staged_files:
        os.replace(tmp_p, dst_p)

    if isinstance(pm, dict) and staged_meta:
        for new_name, new_fn, entry in staged_meta:
            if isinstance(entry, dict):
                entry = dict(entry)
                entry["file"] = new_fn
            pm[new_name] = entry
        save_json(pm, pm_path)


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def vlm_ask(prompt, image_paths=(), max_tokens=64000, reasoning_effort="low",
            timeout=7200, retries=3):
    """发送单次 VLM 请求并返回文本；空响应或网络异常自动重试，最终失败抛出异常。"""
    endpoint = required_env("OPENAI_BASE_URL").rstrip("/") + "/chat/completions"
    api_key = required_env("OPENAI_API_KEY")
    model = required_env("PARTGROUND_VLM_MODEL")
    content = [{"type": "text", "text": prompt}]
    for p in image_paths:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64(p)}"}})
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }).encode("utf-8")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                endpoint, data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {api_key}"})
            raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8")
            d = json.loads(raw)
            txt = (d["choices"][0]["message"].get("content") or "").strip()
            if txt:
                return txt
            last_err = f"empty content (finish_reason={d['choices'][0].get('finish_reason')})"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
        except Exception as e:  # noqa: BLE001
            last_err = type(e).__name__
        time.sleep(5 * attempt)
    raise RuntimeError(f"vlm_ask failed after {retries} tries: {last_err}")


def parse_json_loose(text):
    """从 VLM 文本回复中提取第一个 JSON 对象。"""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"no json in: {text[:200]!r}")
    return json.loads(text[start:end + 1])


def run_blender(script, args, timeout=None, gpu_id=None, log_path=None, capture=False):
    """无头执行 pipeline/blender/ 下的脚本。
    gpu_id: 指定 CUDA_VISIBLE_DEVICES 使用 OptiX；未设置时读取 PARTGROUND_GPU_ID，否则回退 CPU。
    capture=True 时返回 (ok, stdout)，否则返回 (ok, 日志尾部)。
    """
    if timeout is None:
        timeout = int(os.environ.get("PARTGROUND_BLENDER_TIMEOUT", "7200"))
    cmd = [
        BLENDER, "-b", "--factory-startup", "-noaudio",
        "--python-exit-code", "1",
        "--python", os.path.join(BLENDER_SCRIPTS, script), "--",
    ] + [str(a) for a in args]
    env = dict(os.environ)
    if gpu_id is None:
        gpu_id = env.get("PARTGROUND_GPU_ID")
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    if capture:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if log_path:
            with open(log_path, "w", encoding="utf-8") as logf:
                logf.write(proc.stdout or "")
                if proc.stderr:
                    logf.write(proc.stderr)
        return proc.returncode == 0, proc.stdout
    with open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                              timeout=timeout, env=env)
    tail = ""
    if log_path and os.path.exists(log_path):
        with open(log_path, encoding="utf-8", errors="ignore") as f:
            tail = "".join(f.readlines()[-5:])
    return proc.returncode == 0, tail


def apply_renames(blend, renames, rpath, log_path=None):
    """写入重命名映射并调用 rename_apply.py，严格校验场景内实际应用的名称与请求一一对应。"""
    save_json(renames, rpath)
    ok, out = run_blender("rename_apply.py", [blend, rpath], log_path=log_path, capture=True)
    if not ok:
        raise RuntimeError(f"rename_apply failed: {(out or '')[-300:]}")
    line = next((ln for ln in (out or "").splitlines() if ln.startswith("APPLIED_RENAMES_JSON=")), None)
    if not line:
        raise RuntimeError("rename_apply did not emit APPLIED_RENAMES_JSON")
    applied = json.loads(line[len("APPLIED_RENAMES_JSON="):])
    if applied != renames:
        raise RuntimeError(f"rename_apply mapping mismatch: expected {renames}, got {applied}")
    return applied


def run_pool(items, fn, workers=8):
    """使用线程池并发执行 fn(item)，返回 [(item, 'ok'|'err', val|repr)]。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                results.append((it, "ok", fut.result()))
            except Exception as e:  # noqa: BLE001
                results.append((it, "err", repr(e)))
    return results


def source_blend(asset_id):
    """在本地 BlenderKit 源资产目录下定位对应资产的 .blend 文件。"""
    asset_root = os.path.expanduser(required_env("PARTGROUND_ASSET_ROOT"))
    hits = glob.glob(os.path.join(asset_root, asset_id, "file", "*.blend"))
    if not hits:
        raise FileNotFoundError(f"no blend for {asset_id}")
    return hits[0]


def task_dir(asset_id):
    return os.path.join(TASKS_DIR, asset_id)


def is_excluded(asset_id):
    """检查任务是否已被移入 data/excluded/*/<asset_id> 或在 meta.json 中标记 excluded。"""
    excl_root = os.path.join(ROOT, "data", "excluded")
    if os.path.isdir(excl_root):
        for sub in os.listdir(excl_root):
            if os.path.exists(os.path.join(excl_root, sub, asset_id)):
                return True
    m = load_json(os.path.join(task_dir(asset_id), "meta.json"), {})
    return bool(isinstance(m, dict) and m.get("excluded"))


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    """原子写入 JSON 文件：先写入带进程与线程标识的临时文件，再替换目标路径。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_candidates():
    """加载候选资产元数据字典：{id: {id, cat, name, license, size}}。"""
    return load_json(CANDIDATES_META, {})


def read_id_file(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def verify_stage1_state(ids):
    """校验阶段 1 状态：返回 (pending_count, [(aid, err_msg), ...])。"""
    pending = 0
    failed = []
    for aid in ids:
        if is_excluded(aid):
            continue
        td = task_dir(aid)
        mpath = os.path.join(td, "meta.json")
        if not os.path.isfile(mpath):
            failed.append((aid, "missing meta.json after s1a"))
            continue
        m = load_json(mpath, {}) or {}
        filt = m.get("filter")
        if not (isinstance(filt, dict) and isinstance(filt.get("single"), bool)):
            failed.append((aid, "s1a filter failed"))
            continue
        if filt["single"] is False:
            continue
        if (m.get("orientation") or {}).get("done") is not True:
            failed.append((aid, "s1b orientation failed or incomplete"))
            continue
        has_verified_parts = bool(m.get("parts")) and m.get("names_verified") is True
        if not (has_verified_parts or m.get("rig_precleaned") is True):
            failed.append((aid, "fix_rig_widgets pre-clean not completed"))
            continue
        if has_verified_parts:
            continue
        if os.path.exists(os.path.join(td, "verified_names.json")):
            failed.append((aid, "verified_names.json validation or writeback failed in s1c"))
        elif (
            m.get("candidate_names_ready") is True
            and os.path.isfile(os.path.join(td, "work", "parts", "candidate_names.json"))
        ):
            pending += 1
        else:
            failed.append((aid, "s1c candidate naming failed"))
    return pending, failed


def verify_stage2_state(ids, qc_path=None):
    """校验阶段 2 产物与质检完整性：返回 [(aid, err_msg), ...]。"""
    if qc_path is None:
        qc_path = os.path.join(ROOT, "data", "audit", "qc_taskset.json")
    qc_all = load_json(qc_path, {}) or {}
    errors = []
    for aid in ids:
        if is_excluded(aid):
            continue
        td = task_dir(aid)
        m = load_json(os.path.join(td, "meta.json"), {}) or {}
        if (m.get("filter") or {}).get("single") is not True:
            continue
        parts = m.get("parts") or []
        if len(parts) < 2:
            errors.append((aid, "missing or <2 parts in meta.json"))
            continue
        for v in ("front", "side", "top"):
            vp = os.path.join(td, "views", f"{v}.png")
            if not (os.path.isfile(vp) and os.path.getsize(vp) > 0):
                errors.append((aid, f"missing or empty views/{v}.png"))
                break
        for p in parts:
            nm = p["name"]
            pp = os.path.join(td, "parts", f"{nm}.png")
            lp = os.path.join(td, "parts_labeled", f"{nm}.png")
            if not (os.path.isfile(pp) and os.path.getsize(pp) > 0):
                errors.append((aid, f"missing or empty parts/{nm}.png"))
                break
            if not (os.path.isfile(lp) and os.path.getsize(lp) > 0):
                errors.append((aid, f"missing or empty parts_labeled/{nm}.png"))
                break
        qc_rec = qc_all.get(aid)
        if not (isinstance(qc_rec, dict) and isinstance(qc_rec.get("ok"), bool)):
            errors.append((aid, "missing or non-boolean QC result in qc_taskset.json"))
    return errors


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
