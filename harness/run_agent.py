#!/usr/bin/env python3
"""Single-call VLM reconstruction runner."""
import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import client
from inputs import build_input_desc, input_images, public_meta, INPUT_PROTOCOL, GUIDANCE_NAMES

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")


def load_template(track):
    with open(os.path.join(PROMPT_DIR, f"task_{track.lower()}.md"), encoding="utf-8") as f:
        return f.read()


def extract_code(text):
    m = re.findall(r"```(?:python3?|py)\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return max(m, key=len).strip()
    m = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return max(m, key=len).strip()
    return text.strip()


def _is_docstring_expr(stmt):
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _has_executable_code(code):
    if not code or not code.strip():
        return False
    tree = ast.parse(code)
    stmts = [s for s in tree.body if not _is_docstring_expr(s) and not isinstance(s, ast.Pass)]
    return len(stmts) > 0


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path, payload):
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _prepare_out_dir(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    scores_path = os.path.join(out_dir, "scores.json")
    if os.path.lexists(scores_path):
        if os.path.isfile(scores_path) and not os.path.islink(scores_path):
            prior_hash = _sha256_file(scores_path)[:12]
            backup = os.path.join(out_dir, f"scores.previous-{prior_hash}.json")
            if not os.path.exists(backup):
                os.replace(scores_path, backup)
            else:
                os.remove(scores_path)
        else:
            os.remove(scores_path)
    for prev_name in ("eval_error.json", "output.blend", "gen_final.py"):
        prev_path = os.path.join(out_dir, prev_name)
        if os.path.lexists(prev_path):
            os.remove(prev_path)
    shutil.rmtree(os.path.join(out_dir, "parts"), ignore_errors=True)


def run_blender(script_path, workdir, timeout=300):
    """Execute script_path headlessly in workdir and return execution diagnostics."""
    try:
        p = subprocess.run(
            ["blender", "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "--python", script_path],
            cwd=workdir, timeout=timeout, capture_output=True, text=True)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        out_blend = os.path.join(workdir, "output.blend")
        ok = p.returncode == 0 and os.path.isfile(out_blend) and os.path.getsize(out_blend) > 0
        return ok, out[-4000:], p.returncode, sorted(os.listdir(workdir))[:20]
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s", -1, []
    except OSError as exc:
        return False, f"OSERROR: {exc}", -1, []


def run_task(task_dir, model, track, out_dir, rounds=1, reasoning_effort=None,
             api_semaphore=None, blender_semaphore=None):
    started_at, started_clock = time.time(), time.monotonic()
    if rounds != 1:
        raise ValueError("The single-call track permits one returned program, with no modeling-feedback retries")
    if track not in GUIDANCE_NAMES:
        raise ValueError(f"Unknown guidance setting: {track}")

    run_id = uuid.uuid4().hex
    _prepare_out_dir(out_dir)
    eff_effort = client.effective_reasoning_effort(model, reasoning_effort)
    log = {
        "run_id": run_id,
        "status": "running",
        "task": os.path.abspath(task_dir),
        "task_id": os.path.basename(os.path.normpath(task_dir)),
        "model": model,
        "track": track,
        "rounds": [],
        "success": False,
        "artifact_present": False,
        "artifact_sha256": None,
        "t0": started_at,
        "execution_track": "single-call",
        "input_protocol": INPUT_PROTOCOL,
        "guidance": GUIDANCE_NAMES[track],
        "reasoning_effort": reasoning_effort,
        "effective_reasoning_effort": eff_effort,
        "output_token_allowance": 65536,
        "request_timeout_s": 7200,
        "max_request_retries": 8,
    }
    log_path = os.path.join(out_dir, "run_log.json")
    _write_json_atomic(log_path, log)

    try:
        with open(os.path.join(task_dir, "meta.json"), encoding="utf-8") as f:
            spec = json.load(f)
        desc, requirement = build_input_desc(task_dir, track, spec)
        prompt = load_template(track).replace("{INPUT_DESC}", desc).replace("{PART_REQUIREMENT}", requirement)
        imgs = input_images(task_dir, track, spec)
        with open(os.path.join(out_dir, "prompt.md"), "w", encoding="utf-8") as f:
            f.write(prompt)
        with open(os.path.join(out_dir, "input_meta.json"), "w", encoding="utf-8") as f:
            json.dump(public_meta(spec, track), f, ensure_ascii=False, indent=2)

        content = [{"type": "text", "text": prompt}]
        for im in imgs:
            if os.path.exists(im):
                content.append({"type": "image_url", "image_url": {"url": client.img_uri(str(im))}})
        messages = [{"role": "user", "content": content}]

        for r in range(1, rounds + 1):
            rec = {"round": r, "t": time.time()}
            try:
                with api_semaphore if api_semaphore is not None else nullcontext():
                    text, usage, meta = client.chat(
                        model, messages, max_tokens=65536, timeout=7200, max_retries=8,
                        extra={"reasoning_effort": reasoning_effort} if reasoning_effort else None)
            except Exception as e:
                rec["error"] = f"API: {e}"
                log["rounds"].append(rec)
                break
            rec["usage"] = usage
            rec["latency_s"] = meta["latency_s"]
            rec["degraded"] = meta.get("degraded", False)
            rec["request_metadata"] = meta
            if "effective_reasoning_effort" in meta:
                log["effective_reasoning_effort"] = meta["effective_reasoning_effort"]
            code = extract_code(text)
            rec["code_len"] = len(code)
            try:
                has_exec = _has_executable_code(code)
            except (SyntaxError, ValueError) as exc:
                rec["exec_ok"] = False
                rec["returncode"] = 1
                rec["exec_tail"] = f"SyntaxError: {exc}"
                rec["workdir_files"] = []
                with open(os.path.join(out_dir, f"gen_round{r}.py"), "w", encoding="utf-8") as f:
                    f.write(code)
                log["rounds"].append(rec)
                break
            if not has_exec:
                rec["exec_ok"] = False
                rec["returncode"] = -1
                rec["exec_tail"] = "Empty or non-executable program"
                rec["workdir_files"] = []
                with open(os.path.join(out_dir, f"gen_round{r}.py"), "w", encoding="utf-8") as f:
                    f.write(code)
                log["rounds"].append(rec)
                break

            workdir = tempfile.mkdtemp(prefix=f"workspace_{track}_", dir=os.path.abspath(out_dir))
            try:
                script_path = os.path.join(workdir, "gen.py")
                abs_out = os.path.join(workdir, "output.blend")
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(code)
                    f.write(f"\n# PartGround forced save\nimport bpy as _partground_b\n"
                            f"_partground_b.ops.wm.save_as_mainfile(filepath={abs_out!r}, check_existing=False)\n")
                with blender_semaphore if blender_semaphore is not None else nullcontext():
                    ok, tail, rc, files = run_blender(script_path, workdir)
                rec["exec_ok"] = ok
                rec["exec_tail"] = tail[-1500:]
                rec["returncode"] = rc
                rec["workdir_files"] = files
                os.makedirs(out_dir, exist_ok=True)
                shutil.copy(script_path, os.path.join(out_dir, f"gen_round{r}.py"))
                if ok:
                    dst_blend = os.path.join(out_dir, "output.blend")
                    shutil.copy(abs_out, dst_blend)
                    if os.path.isfile(dst_blend) and os.path.getsize(dst_blend) > 0:
                        with open(os.path.join(out_dir, "gen_final.py"), "w", encoding="utf-8") as f:
                            f.write(code)
                        log["artifact_present"] = True
                        log["artifact_sha256"] = _sha256_file(dst_blend)
                        log["success"] = True
                    else:
                        if os.path.lexists(dst_blend):
                            os.remove(dst_blend)
                    log["rounds"].append(rec)
                    break
                log["rounds"].append(rec)
            finally:
                shutil.rmtree(workdir, ignore_errors=True)

        log["status"] = "succeeded" if log["success"] else "failed"
        log["total_s"] = round(time.monotonic() - started_clock, 3)
        log["wall_s"] = log["total_s"]
        _write_json_atomic(log_path, log)
        return log["success"]
    except BaseException as exc:
        log["status"] = "failed"
        log["success"] = False
        log["error"] = f"{type(exc).__name__}: {exc}"
        log["total_s"] = round(time.monotonic() - started_clock, 3)
        log["wall_s"] = log["total_s"]
        _write_json_atomic(log_path, log)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--track", choices=["A1", "A2"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, choices=[1], default=1)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh", "max"])
    a = ap.parse_args()
    ok = run_task(a.task, a.model, a.track, a.out, a.rounds, a.reasoning_effort)
    print("SUCCESS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
