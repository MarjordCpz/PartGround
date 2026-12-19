# PartGround Data Construction Pipeline

Two-stage processing pipeline for constructing standardized benchmark tasks and reference views from local **BlenderKit** candidate 3D assets.

## Configuration and Dependencies

Requires Python 3.10+, `Pillow`, **Blender 4.2**, and an OpenAI-compatible Chat Completions API supporting image inputs (`max_tokens` and `reasoning_effort` parameters). Batch scripts use Bash with inline Python sharding and are compatible with Linux and macOS.

Runtime configuration is supplied via local environment variables; this repository does not contain source asset paths, credentials, or hardcoded endpoints:

| Environment variable | Purpose |
| --- | --- |
| `PARTGROUND_ASSET_ROOT` | Required. Local source asset root laid out as `<asset_id>/file/*.blend`. |
| `BLENDER` | Path or command name for Blender 4.2; falls back to `PARTGROUND_BLENDER`, then `blender` on `PATH`. |
| `OPENAI_BASE_URL` | Required for VLM-assisted stages. OpenAI-compatible API base URL (e.g., `https://api.example.com/v1`); scripts append `/chat/completions`. |
| `OPENAI_API_KEY` | Required for VLM-assisted stages. API access key sent via `Authorization: Bearer`. |
| `PARTGROUND_VLM_MODEL` | Required for VLM-assisted stages. Vision-language model identifier supporting image inputs. |
| `PARTGROUND_GPU_COUNT` | Number of GPUs used by `run_all.sh` (default `1`). |
| `PARTGROUND_GPU_ID` | GPU index bound to an individual Blender render process; assigned automatically per lane in batch runs. |
| `PARTGROUND_BLENDER_TIMEOUT` | Per-invocation headless Blender timeout in seconds (default `7200`). |
| `PARTGROUND_PY` | Python interpreter invoked by batch scripts (default `python3`). |

Each setting is validated only when the corresponding stage runs; `--help` and offline unit tests do not require API credentials. Cycles rendering prefers OptiX GPU acceleration and falls back to CPU automatically when unavailable.

Prepare the candidate asset inventory at `pipeline/candidates_meta.json` (a JSON object keyed by asset ID recording `id`, `cat`, `name`, `license`, `size`, and related source metadata).

## Processing Workflow

```text
Candidate asset pool (candidates_meta.json)
  |
  +-- Stage 1: Asset filtering, rigid orientation standardization, rig-widget cleanup, and human-verified part naming
  |   s1a_filter.py       3-view orbital render -> binary VLM filter (single complete object vs. multi-object scene/collection)
  |   s1b_orient.py       (1) 8-azimuth orbital render -> VLM upright check -> rigid X/Y rotation to +Z up
  |                       (2) Re-render upright object -> VLM front detection -> rigid Z rotation to +X front
  |                       (Rigid whole-object rotations only; clears stale downstream renders/naming on orientation update)
  |   fix_rig_widgets.py  Removes armature rig widgets and excludes assets with < 2 valid geometry parts
  |                       (single-mesh or rig-only assets moved to data/excluded/{single_mesh,rig_only}/)
  |   s1c_name_parts.py   Per-part isolated close-up (iso) and translucent context (ctx) renders ->
  |                       VLM candidate semantic names (candidate_names.json) -> requires human verification
  |                       (verified_names.json) before collision-free two-phase renaming in asset.blend,
  |                       synchronizing work/parts/ image keys and verifying 1-to-1 consistency with meta.json
  |
  +-- Stage 2: Reference view rendering and quality control
      s2_render.py        Renders canonical three-view images (front/side/top) and part views with red-box context insets
      label_parts.py      Resizes part views to 384px with exact semantic name banners (Visual Part Guidance inputs;
                          tracks source image SHA-256 in .source_hashes.json and regenerates on changes)
      qc_taskset.py       Audits canonical three-view renders (recording view SHA-256) to flag blank, distorted,
                          poorly framed, or misoriented samples
```

All local part meshes, part boundaries, and material parameters come directly from the human-authored source assets; preprocessing does not alter local mesh geometry.

## Task Output Layout (`data/tasks/<asset_id>/`)

```text
asset.blend         Canonical upright (+Z up, +X front) reference scene with rig widgets removed and human-verified unique part names
verified_names.json Human-verified part semantic name mapping ({source_object_name: verified_semantic_name})
meta.json           Asset metadata, filter decision, orientation record, and semantic part inventory (names, dimensions, material refs)
views/              front.png / side.png / top.png
parts/              <semantic_name>.png (unoccluded part close-up + bottom-right red-box context inset)
parts_labeled/      <semantic_name>.png (384px part reference image with top exact-name banner) and .source_hashes.json
work/               Intermediate stage artifacts (orbital views, iso/ctx part renders, candidate_names.json, renames.json)
```

## Usage

After setting environment variables and preparing `pipeline/candidates_meta.json`, run from the repository root:

```bash
# Full two-phase gated run (uses PARTGROUND_GPU_COUNT lanes, default 1):
# Pass 1 runs s1a -> s1b -> fix_rig_widgets -> exports candidate_names.json and reports tasks awaiting verification.
# After human review writes data/tasks/<id>/verified_names.json, re-run the same command
# to complete s1c apply -> s2_render -> label_parts -> qc_taskset.
bash pipeline/run_all.sh

# Stage-by-stage execution (ids.txt lists one asset ID per line):
python3 -B pipeline/s1a_filter.py --ids ids.txt --workers 4
python3 -B pipeline/s1b_orient.py --ids ids.txt --workers 2
python3 -B pipeline/fix_rig_widgets.py --ids ids.txt --workers 4
python3 -B pipeline/s1c_name_parts.py --ids ids.txt --workers 2 --export-candidates-only
# After verifying work/parts/candidate_names.json and saving data/tasks/<id>/verified_names.json:
python3 -B pipeline/s1c_name_parts.py --ids ids.txt --workers 2 --apply-verified
python3 -B pipeline/s2_render.py --ids ids.txt --workers 2
python3 -B pipeline/label_parts.py --ids ids.txt --workers 8
python3 -B pipeline/qc_taskset.py --ids ids.txt --workers 8
```

Every stage supports resuming from checkpoints and automatically skips tasks under `data/excluded/`. Lane logs are written to `logs/<stage>_laneNN.log`, and per-asset Blender logs to `logs/<stage>_<id>.log`. During evaluation, `harness/` reads only the fields permitted by the active guidance setting from `meta.json` (part names, plus material and approximate dimension hints under Textual Part Guidance), keeping reference scenes and ground-truth 3D geometry hidden from evaluated models.

Run offline unit tests without Blender or external APIs:

```bash
python3 -B -m unittest discover -s pipeline -p 'test_*.py' -v
```

## Directory Layout

```text
pipeline/
├── common.py                Shared path conventions, strict boolean validation, safe part-filename mapping, Blender invocation, and collision-free rename sync
├── blender/                 Headless Blender scripts (part export, rendering, rigid rotation, two-phase renaming, widget cleanup, and audits)
├── s1a_filter.py            Stage 1a: binary single-complete-object filtering
├── s1b_orient.py            Stage 1b: upright (+Z) and front (+X) rigid orientation standardization
├── fix_rig_widgets.py       Armature rig-widget removal and single-mesh / <2-part exclusion
├── s1c_name_parts.py        Stage 1c: candidate semantic part naming export and human-verified writeback
├── s2_render.py             Stage 2a/2b: canonical three-view and part context-inset rendering
├── label_parts.py           Visual Part Guidance labeled part image generation (with SHA-256 source tracking)
├── qc_taskset.py            Canonical three-view render quality checks (with view SHA-256 binding)
├── select_taskset.py        Stratified proportional sampling over part-count tiers and 12 category groups (proposes 200 candidates; post-QC filtering yields the 185-object agent subset in benchmark_data/agent_subset_ids.txt)
├── detect_*.py / replay_task.py / flip_task.py / bake_nonmesh_task.py / refresh_views.py
├── test_label_parts.py / test_pipeline.py
└── run_all.sh               Multi-lane pipeline runner with human-verification gating and error circuit breaking
```
