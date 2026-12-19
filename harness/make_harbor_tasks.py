#!/usr/bin/env python3
"""Export caller-supplied PartGround tasks to Harbor task directories.

Required inputs: task IDs, data/tasks and data/gt directories, and a reference
solution root containing <task_id>/<A1|A2>/gen.py. Dataset files and reference
solutions are supplied separately; this code export includes neither.
Instructions follow agent_runner.AGENT_TASK and the allowlisted input protocol.
Existing task directories are skipped unless --force is given.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import agent_runner  # noqa: E402
import protocol  # noqa: E402

TRACKS = ("a1", "a2")
EVAL_LIB_FILES = ("run_eval.py", "alignment.py", "geometry.py",
                  "materials.py", "headline.py", "export_glb.py", "evaluation_protocol.py")
TIER_TO_DIFFICULTY = {"T1": "easy", "T2": "medium", "T3": "hard"}

DOCKERFILE = """ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \\
    curl ca-certificates xz-utils python3 python3-pip \\
    libgl1 libglib2.0-0t64 libx11-6 libxext6 libxi6 libxrender1 libxkbcommon0 libsm6 \\
    libxfixes3 libxxf86vm1 libxrandr2 libxinerama1 libxcursor1 \\
    && rm -rf /var/lib/apt/lists/*

# Blender 4.2 LTS; retain the evaluation contract's patch version by default.
ARG BLENDER_VERSION=4.2.22
ARG BLENDER_RELEASE_URL=https://download.blender.org/release/Blender4.2
RUN curl -fsSL "${BLENDER_RELEASE_URL}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \\
    | tar -xJf - -C /opt \\
    && ln -s "/opt/blender-${BLENDER_VERSION}-linux-x64/blender" /usr/local/bin/blender

ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip3 install --break-system-packages --no-cache-dir \\
    --index-url "${PIP_INDEX_URL}" trimesh scipy pillow numpy

COPY inputs /app/

WORKDIR /app
"""

SOLVE_SH = """#!/bin/bash
# Run the caller-supplied reference solution in writable /app. The /solution
# mount is read-only; relative output paths must resolve under /app.
set -e
cp /solution/gen.py /app/gen.py
cd /app
blender -b --factory-startup -noaudio --python-exit-code 1 --python gen.py
"""

TEST_SH = r"""#!/bin/bash
# PartGround evaluation: compare /app/output.blend against /tests/gt/.
# When scoring cannot complete, write diagnostics without reward.json so Harbor
# marks the sample invalid rather than assigning a zero score.
set -e
mkdir -p /logs/verifier

fail() {
    python3 - "$1" <<'PY'
import json, sys
with open("/logs/verifier/evaluation-details.json", "w", encoding="utf-8") as f:
    json.dump({"schema_version": 1, "reward": None, "error": sys.argv[1]},
              f, ensure_ascii=False, indent=1)
PY
    exit 1
}

python3 - <<'PY' || exit 1
import ast, json, os, sys

def fail_detail(msg):
    with open("/logs/verifier/evaluation-details.json", "w", encoding="utf-8") as f:
        json.dump({"schema_version": 1, "reward": None, "error": msg},
                  f, ensure_ascii=False, indent=1)
    sys.exit(1)

ws_status = "/app/workflow_status.json"
if os.path.isfile(ws_status):
    try:
        with open(ws_status, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    if isinstance(st, dict) and st.get("status") == "unsupported":
        fail_detail("workflow reported unsupported")

gen_py = "/app/gen.py"
if not os.path.isfile(gen_py) or os.path.getsize(gen_py) <= 0:
    fail_detail("agent did not produce non-empty /app/gen.py")
try:
    with open(gen_py, encoding="utf-8") as f:
        src = f.read()
    if not src.strip():
        fail_detail("agent produced whitespace-only /app/gen.py")
    ast.parse(src, filename=gen_py)
except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as exc:
    fail_detail(f"invalid /app/gen.py: {type(exc).__name__}")

blend = "/app/output.blend"
if not os.path.isfile(blend) or os.path.getsize(blend) <= 0:
    fail_detail("agent did not produce non-empty /app/output.blend")
PY

cd /tmp
PYTHONPATH=/tests/eval_lib python3 /tests/eval_lib/run_eval.py \
    --gt-dir /tests/gt \
    --gen-blend /app/output.blend \
    --out /tmp/scores.json \
    --workdir /tmp/eval_work || fail "run_eval.py crashed"

PYTHONPATH=/tests/eval_lib python3 - <<'PY' || fail "reward composition failed"
import json, math, sys
from evaluation_protocol import EVALUATION_VERSION

with open("/tmp/scores.json", encoding="utf-8") as f:
    s = json.load(f)
if (s.get("error") or not isinstance(s.get("headline"), dict)
        or s["headline"].get("error")
        or s.get("evaluation_protocol") != EVALUATION_VERSION):
    err = (s.get("error")
           or (s["headline"].get("error") if isinstance(s.get("headline"), dict) else "no headline")
           or f"unexpected evaluation_protocol: {s.get('evaluation_protocol')}")
    with open("/logs/verifier/evaluation-details.json", "w", encoding="utf-8") as f:
        json.dump({"schema_version": 1, "reward": None,
                   "error": f"eval error: {err}"},
                  f, ensure_ascii=False, indent=1)
    sys.exit(1)

h = s["headline"]
l1 = s.get("L1") or {}
keys = ["iou_global", "part_f1@iou0.5", "B_material", "delta_auc", "contact_f_auc"]
vals = [
    h[k] for k in keys
    if isinstance(h.get(k), (int, float)) and not isinstance(h.get(k), bool) and math.isfinite(h[k])
]
if not vals:
    with open("/logs/verifier/evaluation-details.json", "w", encoding="utf-8") as f:
        json.dump({"schema_version": 1, "reward": None,
                   "error": "all headline metrics null"},
                  f, ensure_ascii=False, indent=1)
    sys.exit(1)

out = {
    "evaluation_protocol": s.get("evaluation_protocol"),
    "alignment": s.get("alignment"),
    "reward": round(sum(vals) / len(vals), 4),
    "iou_global": h.get("iou_global"),
    "chamfer": l1.get("chamfer"),
    "part_f1@iou0.5": h.get("part_f1@iou0.5"),
    "part_f1@iou0.25": h.get("part_f1@iou0.25"),
    "SQ": h.get("SQ"), "RQ": h.get("RQ"), "PQ": h.get("PQ"),
    "B_material": h.get("B_material"),
    "delta_auc": h.get("delta_auc"),
    "expen_mean": h.get("expen_mean"),
    "contact_f_auc": h.get("contact_f_auc"),
    "n_matches": h.get("n_matches"),
    "n_gen_parts": h.get("n_gen_parts"),
    "n_gt_parts": h.get("n_gt_parts"),
}
with open("/logs/verifier/reward.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
with open("/logs/verifier/scores_full.json", "w", encoding="utf-8") as f:
    json.dump(s, f, ensure_ascii=False, indent=1)
PY
"""

TASK_TOML = """version = "1.0"

[task]
name = "partground/{task_id}-{track}"
description = "从参考输入重建 3D 物体「{name}」（Blender 4.2 程序化部件结构，{track_desc}）。GT 基白箱评测：部件几何/材质/摆位/装配八项重建指标。"
authors = []
keywords = [
    "3d-modeling",
    "blender",
    "bpy",
    "procedural-modeling",
    "partground",
    "track-{track}",
    "{cat}",
]

[metadata]
author_name = ""
author_email = ""
difficulty = "{difficulty}"
category = "3d-modeling"
tags = [
    "3d-modeling",
    "blender",
    "bpy",
    "partground",
    "track-{track}",
    "{cat}",
    "{tier}",
    "{group}",
]

[verifier]
timeout_sec = 900.0

[agent]
timeout_sec = 7200.0

[environment]
build_timeout_sec = 1200.0
os = "linux"
cpus = 4
memory_mb = 8192
storage_mb = 10240
gpus = 0
allow_internet = false
"""

TRACK_DESC = {"a1": "Textual Part Guidance：三视图、部件名称、材质与尺寸提示",
              "a2": "Visual Part Guidance：三视图、部件名称、部件特写与整体定位图"}


def _toml_escape(value):
    return json.dumps(str(value), ensure_ascii=False)[1:-1]


def build_instruction(task_dir, track, meta, config=None):
    config = config or agent_runner.condition()
    text = agent_runner.build_task_prompt(task_dir, track.upper(), meta, config)
    return text.replace("本目录", "/app").replace("./output.blend", "/app/output.blend")


def make_one(task_id, track, meta, task_info, out_root, force, *,
             reference_root, data_root=None, eval_root=None, workflow="baseline",
             visual_rounds=1, max_workers=None):
    config = agent_runner.condition(workflow, visual_rounds, max_workers)
    data_root = data_root or os.path.join(ROOT, "data")
    eval_root = eval_root or os.path.join(ROOT, "eval")
    td = os.path.join(out_root, "tasks", f"{task_id}-{track}")
    if os.path.isdir(td) and not force:
        contract_path = os.path.join(td, "environment", "inputs", "task_contract.json")
        if not os.path.isfile(contract_path):
            raise ValueError("Existing export has no protocol contract; use a new export root or --force")
        with open(contract_path, encoding="utf-8") as f:
            previous = json.load(f)
        if any(previous.get(k) != v for k, v in config.items()):
            raise ValueError("Existing export uses another condition; use a separate root or --force")
        expected_skill_sha = protocol.skill_sha256() if config["shared_plan"] else None
        if previous.get("skill_sha256") != expected_skill_sha:
            raise ValueError("Existing export uses another skill revision; use a separate root or --force")
        return task_id, track, "skip"

    gen_src = os.path.join(reference_root, task_id, track.upper(), "gen.py")
    if not os.path.isfile(gen_src):
        return task_id, track, "no_gen"

    # Validate all required source images, GT files, and evaluator files before creating td.
    src_task = os.path.join(data_root, "tasks", task_id)
    agent_runner.input_images(src_task, track.upper(), meta)
    missing_gt = [
        os.path.join(data_root, "gt", task_id, fn)
        for fn in ("gt.blend", "manifest.json")
        if not os.path.isfile(os.path.join(data_root, "gt", task_id, fn))
    ]
    if missing_gt:
        raise FileNotFoundError("Missing GT files: " + ", ".join(missing_gt))
    missing_eval = [
        os.path.join(eval_root, fn)
        for fn in EVAL_LIB_FILES
        if not os.path.isfile(os.path.join(eval_root, fn))
    ]
    if missing_eval:
        raise FileNotFoundError("Missing evaluator files: " + ", ".join(missing_eval))

    if os.path.isdir(td):
        shutil.rmtree(td)
    for sub in ("environment/inputs", "solution", "tests/gt", "tests/eval_lib"):
        os.makedirs(os.path.join(td, sub), exist_ok=True)

    with open(os.path.join(td, "environment", "Dockerfile"), "w", encoding="utf-8") as f:
        f.write(DOCKERFILE)

    inputs = os.path.join(td, "environment", "inputs")
    for view in ("front", "side", "top"):
        shutil.copy2(os.path.join(src_task, "views", view + ".png"),
                     os.path.join(inputs, view + ".png"))
    agent_runner.write_public_meta(os.path.join(inputs, "meta.json"), meta, track.upper())
    agent_runner.write_contract(inputs, task_id, [p["name"] for p in meta["parts"]], config)
    agent_runner.write_preview_py(inputs)
    if track == "a2":
        agent_runner._write_parts_labeled(src_task, meta, inputs)

    with open(os.path.join(td, "instruction.md"), "w", encoding="utf-8") as f:
        f.write(build_instruction(src_task, track, meta, config))

    shutil.copy2(gen_src, os.path.join(td, "solution", "gen.py"))
    solve_path = os.path.join(td, "solution", "solve.sh")
    with open(solve_path, "w", encoding="utf-8") as f:
        f.write(SOLVE_SH)
    os.chmod(solve_path, 0o755)

    for fn in ("gt.blend", "manifest.json"):
        shutil.copy2(os.path.join(data_root, "gt", task_id, fn),
                     os.path.join(td, "tests", "gt", fn))
    for fn in EVAL_LIB_FILES:
        shutil.copy2(os.path.join(eval_root, fn),
                     os.path.join(td, "tests", "eval_lib", fn))
    test_path = os.path.join(td, "tests", "test.sh")
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(TEST_SH)
    os.chmod(test_path, 0o755)

    toml = TASK_TOML.format(
        task_id=_toml_escape(task_id),
        track=_toml_escape(track),
        track_desc=_toml_escape(TRACK_DESC[track]),
        name=_toml_escape(task_info.get("name") or task_id[:8]),
        cat=_toml_escape(task_info.get("cat") or "misc"),
        tier=_toml_escape(task_info.get("tier") or "T2"),
        group=_toml_escape(task_info.get("group") or "其他"),
        difficulty=_toml_escape(TIER_TO_DIFFICULTY.get(task_info.get("tier"), "medium")))
    with open(os.path.join(td, "task.toml"), "w", encoding="utf-8") as f:
        f.write(toml)
    return task_id, track, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory containing tasks/")
    ap.add_argument("--ids", required=True, help="Text file with one task ID per line")
    ap.add_argument("--reference-root", required=True,
                    help="Directory containing <task_id>/<A1|A2>/gen.py")
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--eval-root", default=os.path.join(ROOT, "eval"))
    ap.add_argument("--metadata", help="Optional JSON file containing a tasks list with id/name/cat/tier/group")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workflow", choices=agent_runner.WORKFLOWS, default="baseline")
    ap.add_argument("--visual-rounds", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--max-workers", type=int)
    args = ap.parse_args()

    try:
        agent_runner.condition(args.workflow, args.visual_rounds, args.max_workers)
    except ValueError as exc:
        ap.error(str(exc))

    with open(args.ids, encoding="utf-8") as idf:
        ids = [s for l in idf if (s := l.strip()) and not s.startswith("#")]
    task_meta_map = {}
    if args.metadata:
        with open(args.metadata, encoding="utf-8") as f:
            task_meta_map = {t["id"]: t for t in json.load(f)["tasks"]}
    os.makedirs(os.path.join(args.out, "tasks"), exist_ok=True)

    from collections import Counter
    stat = Counter()
    for tid in ids:
        with open(os.path.join(args.data_root, "tasks", tid, "meta.json"), encoding="utf-8") as mf:
            meta = json.load(mf)
        for track in TRACKS:
            _t, _k, s = make_one(tid, track, meta, task_meta_map.get(tid, {}),
                                 args.out, args.force, reference_root=args.reference_root,
                                 data_root=args.data_root, eval_root=args.eval_root,
                                 workflow=args.workflow, visual_rounds=args.visual_rounds, max_workers=args.max_workers)
            stat[s] += 1
            if s not in ("ok", "skip"):
                print(f"  {_t[:8]} {_k} {s}")
    print(f"Exported {len(ids)} tasks × 2 tracks; summary: {dict(stat)}")
    print(f"Output -> {os.path.join(args.out, 'tasks')}")


if __name__ == "__main__":
    main()
