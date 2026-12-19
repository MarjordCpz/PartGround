#!/usr/bin/env python3
"""Generate jobs for a caller-supplied task ID list and model IDs.

Example: python3 make_jobs_v2.py --models MODEL_ID --ids benchmark_data/agent_subset_ids.txt --out jobs.jsonl
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from protocol import WORKFLOWS, condition  # noqa: E402

HERE = _HERE
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="Comma-separated model IDs")
    ap.add_argument("--tracks", default="A1,A2")
    ap.add_argument("--cli", choices=["codex", "claude", "kimi"], help="Optional agent CLI override")
    ap.add_argument("--mode", choices=["agent", "single-call"], default="agent")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workflow", choices=WORKFLOWS, default="baseline")
    ap.add_argument("--visual-rounds", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--max-workers", type=int)
    ap.add_argument("--ids", required=True, help="Text file with one task ID per line")
    ap.add_argument("--tasks-root", default=os.path.join(ROOT, "data", "tasks"))
    ap.add_argument("--runs-root", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not (0 < args.timeout <= 7200):
        ap.error("--timeout must be in (0, 7200]")
    if args.mode != "agent" and (args.workflow != "baseline" or args.visual_rounds != 1 or args.max_workers is not None):
        ap.error("Workflow, visual-round, and max-workers options apply only to agent jobs")
    try:
        config = condition(args.workflow, args.visual_rounds, args.max_workers)
    except ValueError as exc:
        ap.error(str(exc))

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        ap.error("--models must name at least one model ID")
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    if not tracks or any(t not in ("A1", "A2") for t in tracks):
        ap.error("Each entry in --tracks must be A1 or A2")

    with open(args.ids, encoding="utf-8") as idf:
        ids = [s for l in idf if (s := l.strip()) and not s.startswith("#")]

    condition_tag = f"{args.mode}_{args.workflow}_r{args.visual_rounds}"
    if config["parallel_builders"]:
        condition_tag += f"_w{args.max_workers}"
    if args.reasoning_effort:
        condition_tag += f"_{args.reasoning_effort}"

    jobs = []
    for m in models:
        mtag = m.replace("/", "_")
        for tid in ids:
            task_dir = os.path.join(args.tasks_root, tid)
            for tr in tracks:
                jobs.append({
                    "model": m, "task": task_dir, "track": tr, "mode": args.mode, "cli": args.cli,
                    "reasoning_effort": args.reasoning_effort,
                    "workflow": args.workflow, "visual_rounds": args.visual_rounds,
                    "max_workers": args.max_workers,
                    "out": os.path.join(args.runs_root, mtag, condition_tag, tid, tr),
                    "timeout": args.timeout,
                })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} jobs -> {args.out}  (models={len(models)} tasks={len(ids)} tracks={tracks})")


if __name__ == "__main__":
    main()
