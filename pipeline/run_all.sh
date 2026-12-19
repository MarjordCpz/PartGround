#!/bin/bash
# 全量数据构建流水线：
# s1a 单物体过滤 → s1b 正立与正面朝向标准化 → fix_rig_widgets 移除骨骼控制柄并剔除 <2 部件资产 →
# s1c 部件语义候选导出与人工核验写回 → s2 三视图与部件视图渲染 →
# label_parts 生成带语义名称标签的部件输入图 → qc_taskset 渲染质量检查。
# 若尚有任务正常导出了 candidate_names.json 等待人工提供 verified_names.json，脚本提示后暂停退出(0)；
# 若阶段执行异常、控制柄预清理未完成、核验写回失败或阶段 2 产物/质检缺失，脚本报告错误并以非零状态码(1)退出。
# 用法: bash pipeline/run_all.sh [lanes]   （默认 1 车道，PARTGROUND_GPU_COUNT 指定 GPU 数）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LANES=${1:-1}
GPU_COUNT=${PARTGROUND_GPU_COUNT:-1}
PY=${PARTGROUND_PY:-python3}

[[ "$LANES" =~ ^[1-9][0-9]*$ && "$GPU_COUNT" =~ ^[1-9][0-9]*$ ]] || {
  echo "lanes and PARTGROUND_GPU_COUNT must be positive integers" >&2
  exit 1
}
: "${PARTGROUND_ASSET_ROOT:?Set PARTGROUND_ASSET_ROOT to the source asset directory}"
: "${OPENAI_BASE_URL:?Set OPENAI_BASE_URL to the compatible API base URL}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY in your local environment}"
: "${PARTGROUND_VLM_MODEL:?Set PARTGROUND_VLM_MODEL to the provider model ID}"

mkdir -p logs data/tasks work/pipeline_batch
"$PY" -B -c "import PIL" 2>/dev/null || { echo "Missing Pillow: pip install pillow" >&2; exit 1; }

rm -f work/pipeline_batch/chunk_*
"$PY" -B - "$LANES" <<'EOF'
import json, pathlib, sys; sys.path.insert(0, "pipeline"); import common as C
raw = sorted(json.loads(pathlib.Path("pipeline/candidates_meta.json").read_text(encoding="utf-8")))
lanes, ids = int(sys.argv[1]), [i for i in raw if not C.is_excluded(i)]
print(f"candidates: {len(ids)} (active out of {len(raw)})")
pathlib.Path("work/pipeline_batch/all_ids.txt").write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
n = min(lanes, len(ids))
for i in range(n):
    pathlib.Path(f"work/pipeline_batch/chunk_{i:02d}").write_text("\n".join(ids[i * len(ids) // n : (i + 1) * len(ids) // n]) + "\n", encoding="utf-8")
EOF

shopt -s nullglob
CHUNKS=(work/pipeline_batch/chunk_*)
if [[ ${#CHUNKS[@]} -eq 0 ]]; then
  echo "No candidate tasks to process; exiting."
  exit 0
fi

run_stage () {
  local stage=$1 workers=$2
  local pids=() rc=0
  echo "===== $stage start $(date '+%F %T') ====="
  for c in "${CHUNKS[@]}"; do
    local lane=${c##*_}
    PARTGROUND_GPU_ID=$((10#$lane % GPU_COUNT)) "$PY" -B "pipeline/$stage" --ids "$c" --workers "$workers" \
      > "logs/${stage%.py}_lane$lane.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
  done
  echo "===== $stage done  $(date '+%F %T') ====="
  grep -h "done:" "logs/${stage%.py}_lane"*.log || true
  return "$rc"
}

run_stage s1a_filter.py 4
run_stage s1b_orient.py 2
run_stage fix_rig_widgets.py 4
run_stage s1c_name_parts.py 2

PENDING_VERIFY=$("$PY" -B - <<'EOF'
import pathlib, sys; sys.path.insert(0, "pipeline"); import common as C
ids = [x.strip() for x in pathlib.Path("work/pipeline_batch/all_ids.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
pending, failed = C.verify_stage1_state(ids)
if failed:
    for aid, msg in failed[:20]:
        print(f"STAGE_ERROR {aid}: {msg}", file=sys.stderr)
    sys.exit(1)
print(pending)
EOF
)

if [[ "$PENDING_VERIFY" -gt 0 ]]; then
  echo "PENDING_HUMAN_VERIFICATION: $PENDING_VERIFY task(s) have candidate part names exported under data/tasks/<id>/work/parts/candidate_names.json."
  echo "Review the isolated/context renders, save confirmed mappings to data/tasks/<id>/verified_names.json, and re-run bash pipeline/run_all.sh to apply verified names and run remaining stages."
  exit 0
fi

run_stage s2_render.py 2
run_stage label_parts.py 8
run_stage qc_taskset.py 8

"$PY" -B - <<'EOF'
import pathlib, sys; sys.path.insert(0, "pipeline"); import common as C
ids = [x.strip() for x in pathlib.Path("work/pipeline_batch/all_ids.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
errors = C.verify_stage2_state(ids)
if errors:
    for aid, msg in errors[:20]:
        print(f"STAGE2_ERROR {aid}: {msg}", file=sys.stderr)
    sys.exit(1)
EOF

echo "ALL_STAGES_DONE $(date '+%F %T')"
