# Coordination contracts

Read this when preparing worker tasks, validating a plan, or integrating returned code. Keep records proportional to object complexity; compact JSON and short role briefs are sufficient.

## Task contract and plan

Transcribe `task_contract.json` from the actual allowed task instructions, independently of the proposed plan. Required fields:

```json
{
  "task_id": "example-object",
  "required_names": ["Body", "Left support", "Right support"],
  "max_workers": 2,
  "max_visual_reviews": 1,
  "max_corrections": 1
}
```

The numbers above illustrate the schema, not permission to exceed a harness limit. Record additional time/token/call limits alongside these fields when supplied. The coordinator must allocate the total budget across all roles. The helper checks only its documented fields; enforce time/token/call limits through the actual harness and verify their remaining allowance before dispatch or retries. A successful plan check is not evidence that a run has stayed within those other limits.

A minimal matching `plan.json` is:

```json
{
  "task_id": "example-object",
  "revision": "p1",
  "max_workers": 2,
  "visual_reviews": 1,
  "corrections": 1,
  "parts": [
    {"name": "Body", "owner": "body-builder", "depends_on": []},
    {"name": "Left support", "owner": "support-builder", "depends_on": ["Body"]},
    {"name": "Right support", "owner": "support-builder", "depends_on": ["Body"]}
  ]
}
```

Extend each part entry with `local_frame`, `estimated_bounds`, `shape_features`, `interfaces`, and `material_intent`. At the plan level record `object_frame`, `dimensions`, allowed `input_files`, and the model/effort configuration. The script validates task identity, exact name coverage, ownership, dependencies, cycles, and selected budget caps. It does **not** validate visual fidelity, geometry, the correctness of transcription, or compliance with unprovided limits.

Run:

```sh
python3 /path/to/partground-multi-agent/scripts/check_plan.py task_contract.json plan.json
```

Record each interface as a named point/frame in the agreed object or part-local frame, its partner, and an intended contact or clearance. Name shared parameters explicitly. A world placement is derived once from the plan; do not also bake that placement into returned local geometry. If geometry is already in world coordinates, declare this and do not transform it a second time.

Dependencies concern construction inputs, not a requirement that the complete object be a single connected graph. A worker owning several dependent parts can build them internally in order. Distinct owners may be dispatched together only when their required interfaces and dimensions are already frozen.

## Builder task brief

Supply a concrete brief containing these fields, filled from the task and plan:

- **Role / ownership:** construct only the listed exact part names; keep their grouping.
- **Inputs:** allowed overall views, the assignment's available part evidence, and plan revision.
- **Frame / interfaces:** named parameters, local frame, expected placement owner, and shared anchors.
- **Geometry / material:** distinguishing shape features, material cues, and unresolved observations.
- **Writable scope:** one assigned directory; coordinator files and other workers' files are read-only.
- **Deliverables:** constructors plus `handoff.json`; no saves or global scene resets at import time.
- **Budget:** remaining team limits and allocated call/time allowance; no private preview renders.
- **Model / reasoning:** exactly the coordinator's configured model and effort;
  retain the actual host invocation records, not only the requested values.

Suggested constructor contract:

```python
def build_parts(params):
    # Return {exact_part_name: blender_mesh_object}; geometry is part-local.
    # No camera/light changes, scene reset, global save, or undeclared file I/O.
    ...
```

The coordinator may choose a different signature if it makes integration clearer, but communicates it before delegation. A handoff records the owner, consumed plan revision, exact returned names, source files, coordinate convention, interface values, and known limitations. Reject a stale revision or unexpected name before integration. If the final task accepts only one script, the coordinator assembles a self-contained version instead of leaving imports of worker files.

## Reviewer task brief

Use a fresh image-capable context. Provide the original allowed evidence and the current complete-object preview with its script revision. Request a short ordered issue list:

```json
{
  "reviewed_revision": "build-3",
  "issues": [
    {
      "id": "issue-1",
      "dimension": "placement",
      "parts": ["Left support"],
      "evidence": "The visible gap to the body is larger than in the side reference.",
      "priority": "high",
      "suggestion": "Check the shared support-to-body offset.",
      "uncertainty": "The hidden attachment surface is not visible."
    }
  ]
}
```

`dimension` distinguishes overall shape, part shape, placement, contact/penetration, and material appearance. Prioritize a concrete defect, not a generic quality score. The reviewer does not modify artifacts. Freeze unrelated edits throughout preview, review, and correction. The coordinator records which issue consumed the permitted correction and the resulting revision. A new code revision invalidates an earlier review for further edits; with no preview budget remaining, finish using non-render validation and mark visual verification pending. Independently compare each handoff's revision to the active plan; `check_plan.py` checks that a revision exists, not whether an external artifact is current.

## Failure and resource records

If a worker fails, the coordinator may repair or reassign within the original task budget. Record the substitution; do not hide failed calls or grant a replacement worker a new full-task budget. If delegation or reviewer vision is unavailable, end as unsupported or obtain acceptance for a separately labeled fallback.

Keep a run record with task ID, guidance condition, skill revision, model/effort for every role, harness version, start/end timestamps, unique call identifiers, raw per-call usage, assignments, artifact revisions, execution errors, preview count, selected correction, and final paths/status. Distinguish completed execution, compliance with the output contract, and perceived visual quality.

The CLI harness records the requested condition, elapsed wall time, output artifacts,
and shared preview usage, while host invocation logs capture native subagent calls
and per-call token usage. When an exported Harbor contract leaves model or reasoning
fields null, resolve them from the active host configuration for every role rather
than substituting a separate worker default.

For controlled workflow comparisons, keep the task IDs, input files, per-model harness, reasoning setting, evaluator, and resource policy identical across conditions. Retain failed tasks in execution-rate denominators and report each metric's valid coverage.
