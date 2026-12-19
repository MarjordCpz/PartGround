#!/usr/bin/env python3
"""Batch dispatcher for model × task × guidance reconstruction runs.

Usage: python3 run_batch.py --jobs jobs.jsonl --workers 6
Each line of jobs.jsonl: {"model": "...", "task": "<task_dir>", "track": "A1", "out": "<out_dir>"}
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import subprocess
import sys
from threading import BoundedSemaphore
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol
import run_agent
from inputs import INPUT_PROTOCOL

VALID_MODES = ("agent", "single-call", "vlm")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def skip_done(job, rounds):
    out = job["out"]
    log_path = os.path.join(out, "run_log.json")
    blend_path = os.path.join(out, "output.blend")
    if not os.path.isfile(log_path) or not os.path.isfile(blend_path):
        return False
    if os.path.getsize(blend_path) <= 0:
        return False
    try:
        with open(log_path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return False
    if not isinstance(d, dict) or d.get("success") is not True:
        return False
    logged_task = d.get("task")
    if not isinstance(logged_task, str) or not logged_task.strip():
        return False
    if os.path.abspath(str(logged_task)) != os.path.abspath(str(job["task"])):
        return False
    artifact_sha = d.get("artifact_sha256")
    if (not isinstance(artifact_sha, str)
            or not artifact_sha.strip()
            or artifact_sha != _sha256_file(blend_path)):
        return False

    mode = job.get("mode", "agent")
    if mode not in VALID_MODES:
        return False
    expected_track = "agent" if mode == "agent" else "single-call"
    same = (
        d.get("model") == job["model"]
        and d.get("track") == job["track"]
        and d.get("reasoning_effort") == job.get("reasoning_effort")
        and d.get("input_protocol") == INPUT_PROTOCOL
        and d.get("execution_track") == expected_track
    )
    if not same:
        return False

    if mode == "agent":
        try:
            current_config = dict(protocol.condition(
                job.get("workflow", "baseline"),
                job.get("visual_rounds", 1),
                job.get("max_workers"),
            ))
        except ValueError:
            return False
        if current_config["shared_plan"]:
            current_config["skill_sha256"] = protocol.skill_sha256()
        requested = d.get("requested_protocol") or {}
        return (
            requested.get("workflow") == current_config["workflow"]
            and requested.get("max_visual_reviews") == current_config["max_visual_reviews"]
            and requested.get("max_workers", 1) == current_config["max_workers"]
            and requested.get("wall_limit_s") == job.get("timeout", 7200)
            and requested.get("skill_sha256") == current_config.get("skill_sha256")
            and (job.get("cli") is None or d.get("cli") == job["cli"])
        )

    rounds_logged = d.get("rounds")
    if isinstance(rounds_logged, list) and rounds_logged and len(rounds_logged) != rounds:
        return False
    return (
        rounds == 1
        and d.get("output_token_allowance") == 65536
        and d.get("request_timeout_s") == 7200
        and d.get("max_request_retries") == 8
    )


def run_one(job, rounds, max_attempts=1, api_semaphore=None, blender_semaphore=None):
    import random, time as _t
    _t.sleep(random.uniform(0, 8))  # Stagger starts to avoid bursts of simultaneous requests.
    out = job["out"]
    os.makedirs(out, exist_ok=True)
    if skip_done(job, rounds):
        return {**job, "status": "skip_done"}
    mode = job.get("mode", "agent")
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown execution mode: {mode}")
    runner = "agent_runner.py" if mode == "agent" else "run_agent.py"
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), runner),
           "--task", job["task"], "--model", job["model"],
           "--track", job["track"], "--out", out]
    if mode != "agent":
        if rounds != 1:
            raise ValueError("Single-call evaluation requires --rounds 1")
        if (job.get("workflow", "baseline") != "baseline"
                or job.get("visual_rounds", 1) != 1
                or job.get("max_workers") is not None):
            raise ValueError("Single-call jobs cannot request agent workflow/revision conditions")
        t0 = time.monotonic()
        try:
            ok = run_agent.run_task(job["task"], job["model"], job["track"], out,
                                    rounds=1, reasoning_effort=job.get("reasoning_effort"),
                                    api_semaphore=api_semaphore, blender_semaphore=blender_semaphore)
            status, err = ("success", "") if ok else ("failed", "See run_log.json")
        except Exception as exc:
            status, err = "failed", type(exc).__name__
        return {**job, "status": status, "err": err, "wall_s": round(time.monotonic() - t0, 3),
                "job_attempts": 1, "job_retries_disabled": max_attempts != 1}
    else:
        cmd += ["--timeout", str(job.get("timeout", 7200))]
        cmd += ["--workflow", job.get("workflow", "baseline"),
                "--visual-rounds", str(job.get("visual_rounds", 1))]
        if job.get("max_workers") is not None:
            cmd += ["--max-workers", str(job["max_workers"])]
        if job.get("cli"):
            cmd += ["--cli", job["cli"]]
        if job.get("reasoning_effort"):
            cmd += ["--reasoning-effort", job["reasoning_effort"]]
    # Retry failed API requests inside a single invocation, never restart a
    # completed/failed modeling attempt with a fresh wall/render budget.
    outer_timeout = job.get("timeout", 7200) + 300
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, timeout=outer_timeout, capture_output=True, text=True)
        status = "success" if p.returncode == 0 and (p.stdout or "").strip().endswith("SUCCESS") else "failed"
        err = "" if status == "success" else ((p.stdout or "") + (p.stderr or ""))[-800:]
    except subprocess.TimeoutExpired:
        status, err = "timeout", "batch-level timeout"
    return {**job, "status": status, "err": err, "wall_s": round(time.monotonic() - t0, 3),
            "job_attempts": 1, "job_retries_disabled": max_attempts != 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--task-workers", "--workers", dest="task_workers", type=int,
                    help="Maximum tasks in flight (--workers alias); distinct from stage concurrency")
    ap.add_argument("--api-workers", type=int, default=8, help="Single-call requests per model/effort/guidance configuration")
    ap.add_argument("--blender-workers", type=int, default=6, help="Single-call Blender executions across the batch")
    ap.add_argument("--rounds", type=int, choices=[1], default=1)
    ap.add_argument("--max-attempts", type=int, choices=[1], default=1,
                    help="One task invocation; request retries happen inside the runner")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    with open(args.jobs, encoding="utf-8") as jf:
        jobs = [json.loads(l) for l in jf if l.strip()]
    for j in jobs:
        mode = j.get("mode", "agent")
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown execution mode: {mode}")
    if args.api_workers < 1 or args.blender_workers < 1 or (args.task_workers is not None and args.task_workers < 1):
        ap.error("Concurrency limits must be positive")
    configurations = {(j["model"], j.get("reasoning_effort"), j["track"]) for j in jobs if j.get("mode", "agent") != "agent"}
    api_limits = {key: BoundedSemaphore(args.api_workers) for key in configurations}
    blender_limit = BoundedSemaphore(args.blender_workers)
    agent_count = sum(j.get("mode", "agent") == "agent" for j in jobs)
    task_workers = args.task_workers or max(1, agent_count + len(configurations) * args.api_workers
                                            + (args.blender_workers if configurations else 0))
    print(f"Dispatching {len(jobs)} jobs: max_in_flight={task_workers}, api_per_config={args.api_workers}, blender={args.blender_workers}")
    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=task_workers) as ex:
        futs = {ex.submit(run_one, j, args.rounds, args.max_attempts,
                          api_limits.get((j["model"], j.get("reasoning_effort"), j["track"])), blender_limit): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            r["dispatch_limits"] = {"task_workers": task_workers,
                                    "api_workers_per_configuration": args.api_workers,
                                    "single_call_blender_workers": args.blender_workers}
            results.append(r)
            done += 1
            print(f"[{done}/{len(jobs)}] {r['status']:10s} {r['model']:30s} {os.path.basename(r['task'])} {r['track']} {r.get('wall_s','')}s")
    if args.report:
        rep = args.report
    else:
        stem, _ = os.path.splitext(args.jobs)
        rep = f"{stem}_report.json"
        if os.path.abspath(rep) == os.path.abspath(args.jobs):
            rep = f"{args.jobs}_report.json"
    os.makedirs(os.path.dirname(os.path.abspath(rep)), exist_ok=True)
    with open(rep, "w", encoding="utf-8") as rf:
        json.dump(results, rf, ensure_ascii=False, indent=1)
    from collections import Counter
    print("Summary:", dict(Counter(r["status"] for r in results)))
    print("Report ->", rep)


if __name__ == "__main__":
    main()
