---
name: partground-multi-agent
description: Coordinate multiple coding agents to reconstruct a part-structured Blender object from supplied views and part specifications. Use for PartGround-style reference modeling when separate part builders and an independent visual reviewer are available; preserve the task's input, output, and resource limits.
metadata:
  version: "0.1.0"
---

# PartGround Multi-Agent Modeling

Produce one reproducible Blender program and its assembled scene. A coordinator owns the scene and shared dimensions, builders own disjoint sets of specified parts, and a separate reviewer diagnoses the complete assembly. This skill specifies an execution procedure; it does not contain benchmark results.

## Establish the task contract

Read the actual task instruction before planning. Record its permitted images and metadata fields, exact part names, coordinate convention, Blender version, output files, and limits on time, tokens, calls, renders, and corrections. Use `references/coordination.md` for the handoff format and role briefs.

When the harness supplies `task_contract.json`, preserve that contract rather than
reconstructing its limits from a proposed plan. Its workflow switches are
authoritative: `shared-plan` disables delegated builders and fresh review;
`plan-parallel` disables fresh review; `plan-review` keeps construction with the
coordinator and enables only a fresh reviewer; `full-skill` enables all three.
Disabled roles must not be simulated or silently enabled. All roles use the
same model and reasoning configuration as the coordinator. If the host cannot
provide a required role, parallel execution, image access, or that configuration,
record the condition as unsupported; do not label a fallback as the requested run.

- In PartGround, both guidance settings provide overall views and part names. Textual guidance additionally supplies the declared hints; Visual guidance supplies the declared close-ups and context views. Inspect the current task rather than assuming every field in a nearby metadata file is permitted.
- Use only task-supplied reference evidence. Keep source scenes, ground-truth geometry, evaluator outputs, hidden annotations, and other task solutions outside every agent's context. Do not search for replacement assets or synthesize additional reference evidence.
- Preserve the exact semantic grouping in the task. A named part may contain several disconnected pieces or repeated instances. Do not split it into new scored names, merge different required names, or enforce one universal instance convention.
- Task limits apply to the **whole team**, including nested calls. Under the benchmark protocol, use at most one rendered visual self-check and one correction of the most evident discrepancy. Do not add per-worker previews, extra reference views, or an unbudgeted second review.
- Use real, separate agent invocations. If the harness lacks delegation or independent image-capable review, report the missing capability; do not simulate several roles in one conversation and label the result multi-agent. A single-agent fallback is a separate condition and requires the user's acceptance.

## Plan a common object before delegation

The coordinator estimates the overall envelope, orientation, main negative spaces, and a few shared dimensions from the allowed references. Write a compact `plan.json` containing:

- the exact required names, part ownership, and planning revision;
- one object frame, named dimension parameters, and part-local frames;
- each part's estimated local bounds and distinctive shape features;
- anchors to neighboring parts, intended contacts or clearances, and dependencies;
- per-part material intent, including which observations support color, roughness, or metallicity and which remain uncertain.

These quantities are estimates from the visible inputs, not hidden ground-truth measurements. Choose modeling operations appropriate to the shape: profiles, curves, sweeps, surface meshes, bevels, and Boolean features may be needed beyond primitive assembly.

Freeze a revision before dispatch. Give one builder exclusive ownership of each named part; group tightly coupled or repeated geometry into the same assignment while preserving separate required names. Prefer a small number of coherent assignments over one agent per mesh. Use only the concurrency allowed by the harness, keeping integration work with the coordinator. Run `scripts/check_plan.py` against the separately transcribed task contract before dispatch.

## Delegate independent construction

Use the available harness's actual subagent facility. For an evaluation row, keep the same model and reasoning configuration across coordinator, builders, and reviewer unless heterogeneous execution is explicitly a separate experimental condition. Never silently substitute a cheaper or unavailable model.

Each builder receives the shared plan, the full allowed overall views, its permitted part evidence, and a scoped role brief from `references/coordination.md`. It writes only its assigned artifact directory. It returns part-local geometry constructors, materials, interface locations, and a concise uncertainty report. It must not overwrite `gen.py`, save the shared scene, move the camera, change shared dimensions, or edit another builder's parts.

Part constructors take the coordinator's parameters, create only their required named meshes, and return handles for placement. For symmetry or repetition, share construction parameters without duplicating or dropping semantic identities. Bind an actual Principled BSDF material to each designated part; do not use viewport color as a substitute. Agree shared appearance parameters centrally while keeping the task-required material assignments.

If an interface must change, the builder proposes a revision to the coordinator. The coordinator updates affected assignments and rejects stale handoffs; workers do not independently guess conflicting attachment positions. Parallelize only work whose geometry and interfaces are sufficiently specified. Build dependent groups after their prerequisites stabilize.

## Integrate without losing part identity

The coordinator is the sole writer of the assembled program. Compose the returned constructors in dependency order, derive placement from the shared frame/anchor parameters, and apply each local-to-object transform once. Rebuild from a clean scene so results do not depend on the interactive Blender state.

Use permitted non-render checks to inspect:

- exact required mesh names, no duplicates or helper meshes in the delivered asset;
- nonempty geometry, finite coordinates, and valid scene bounds;
- scale, orientation, and estimated interface/clearance consistency;
- per-part node materials and parameter assignments;
- whether the saved scene corresponds to the current script revision.

These checks establish construction consistency, not reference fidelity. Bounding-box overlap alone does not prove collision, and separate connected components do not prove a defect. Preserve intended openings, thin surfaces, articulated gaps, and overlaps supported by the reference; do not weld all parts or impose watertightness, printability, or a single connected solid.

Inline generated helper modules into the final script if the task forbids external code dependencies. Deliver the exact filenames and final-response format required by the task (normally `gen.py` and `output.blend`). Temporary modular work must not make the delivered program depend on worker directories.

## Review once, then make a targeted correction

Spend the permitted visual self-check on the complete assembled object. Freeze unrelated edits while rendering, reviewing, and applying the selected correction. Attach the current script/plan revision to the generated preview. Invoke a fresh reviewer context with the allowed reference views, that preview, part names, and necessary plan/code excerpts. Exclude the builders' self-assessments so the reviewer judges the artifacts.

Ask for concrete issues in overall shape, in-situ part geometry, relative placement/contact, and per-part appearance. Each issue names the affected parts, the visible evidence, and a bounded correction. The reviewer must distinguish observation from uncertain inference and must not claim numerical IoU, ground-truth contact, or material error from images.

The coordinator selects the most evident permitted correction and routes it to the owning builder, or adjusts the shared assembly parameters if placement is responsible. A correction can span both sides of one interface; it is not permission to rewrite unrelated parts. Accept no edit based on a preview from an older script revision. Rebuild and perform permitted non-render checks after the patch. With one preview allowed, do not render again or claim visual verification of the corrected output.

Stop at the task's deadline or exhausted correction budget. Preserve the last executable artifact and report residual defects honestly; a contract failure or incomplete part remains a failure rather than an invitation to drop a required part.

## Record the actual run

Record the skill revision, task and input condition, model/effort and harness version, agent IDs and roles, owned parts, actual call IDs, artifact revisions, review/correction history, and completion status. Keep this evidence in a task-local run record when the task permits ancillary files.

Measure wall time from task start to final artifact, including integration and retries; parallel worker durations are not added to obtain wall time. Sum token usage over unique coordinator/worker/reviewer calls, retaining the provider's raw usage fields and avoiding duplicate cached-token counts. Missing usage is unknown, not zero. Log every failure and attempted task. Only the held-out evaluator computes benchmark metrics after generation; never use its scores to direct the modeling run.
