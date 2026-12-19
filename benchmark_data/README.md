# Ground-Truth Manifests and Source Assets

This directory contains the ground-truth (GT) metadata archive, benchmark task-ID lists, and source-asset preparation instructions for **PartGround-Bench**. Structured part annotations in each manifest also define the target semantic part inventory and guidance-specific hints consumed by the evaluation harness.

## Included files

| File | Contents |
| --- | --- |
| [gt_manifest.tar.gz](gt_manifest.tar.gz) | 1,195-object reference GT manifest archive (`gt_manifest/<task_id>.json`) |
| [task_ids.txt](task_ids.txt) | 1,195 full benchmark task IDs, one per line |
| [agent_subset_ids.txt](agent_subset_ids.txt) | 185-object agent evaluation subset task IDs, one per line |
| [manifest_index.csv](manifest_index.csv) | 1,195-object source identifier, part count, and reference metadata index |

Each manifest records a reference object's semantic part inventory, geometric bounds, representative material parameters, and reference metadata. Source `.blend` assets and rendered task views are prepared locally using the instructions below.

## Downloading the original assets

Original 3D models come from **BlenderKit**. Browse the [BlenderKit model library](https://www.blenderkit.com/?query=category_subtree:model+order:-created) and install the official add-on from the [BlenderKit download page](https://www.blenderkit.com/get-blenderkit/) to obtain assets under your own account and each asset's license terms. This repository does not redistribute raw source `.blend` files or service credentials.

Each manifest preserves a provenance identifier in its `source` field using the following URI scheme:

```text
blendkit://object/<asset_id>/file/blend_<file_id>.blend
```

Here `<asset_id>` and `name` identify the **BlenderKit** model entry, and `<file_id>` identifies the specific blend-file variant (`blendkit://object/...` is an internal provenance string rather than an HTTP URL).

For local preprocessing, place downloaded source files under:

```text
/path/to/assets/
  <asset_id>/file/blend_<file_id>.blend
```

and set `PARTGROUND_ASSET_ROOT=/path/to/assets`. See [pipeline/README.md](../pipeline/README.md) for filtering, upright/front orientation, human-verified part naming, rig-widget removal, and reference view rendering. Evaluation requires processed reference scenes (`gt.blend`) whose upright orientation, part decomposition, and semantic object names match the corresponding GT manifests.

## JSON fields

| Field | Meaning |
| --- | --- |
| `task_id`, `source`, `name`, `cat` | Task identifier, provenance URI (`blendkit://object/...`), object name, and source category |
| `tier`, `group` | Part-count tier (`T1`/`T2`/`T3` on the 185-object agent subset, otherwise `null`) and high-level category group |
| `diag_m`, `bbox` | Reference bounding-box diagonal $D$ in metres and axis-aligned bounds |
| `parts` | Named reference parts with vertex/face counts, dimensions, centre, material references, UV flag, and optional parent |
| `materials` | Material names mapped to shader-node usage, texture descriptors, and representative PBR values |
| `contact_graph`, `eps_contact` | Static proximity summary and single-threshold distance metadata exported from the source reference scene |
| `symmetry` | Reference mirror-symmetry diagnostics |

`parts[].materials` indexes into the top-level `materials` dictionary. When a material attribute is texture-driven (`"linked"`), the evaluator resolves textures directly from the exported reference scene (`gt.blend`). While `contact_graph` (and `contact_edge_count` in `manifest_index.csv`) records a static proximity summary exported from the reference asset, the official evaluation protocol (`contact_v2`) computes three-threshold contact graphs $E_G(\eta D)$ and $E_P(\eta D)$ ($\eta \in \{0.0025, 0.005, 0.01\}$) and enforces the $|E_G(0.005D)| \ge 5$ task-validity threshold live via deterministic 1,500-point (`seed=0`) area-weighted surface sampling on both the scale-normalized reference scene and the rigidly aligned predicted scene. Coordinate normalization, shared whole-object rigid alignment, and metric calculations are implemented in [eval/build_gt_manifest.py](../eval/build_gt_manifest.py) and [eval/run_eval.py](../eval/run_eval.py).

## Loading manifests for evaluation

From the repository root, unpack the manifest archive into the local `data/` directory:

```sh
mkdir -p data
tar -xzf benchmark_data/gt_manifest.tar.gz -C data
```

Copy each unpacked manifest to `data/gt/<task_id>/manifest.json`:

```python
from pathlib import Path
import json
import shutil

for src in sorted(Path("data/gt_manifest").glob("*.json")):
    record = json.loads(src.read_text(encoding="utf-8"))
    assert record["task_id"] == src.stem
    dst = Path("data/gt") / src.stem / "manifest.json"
    if dst.exists() and dst.read_bytes() != src.read_bytes():
        raise FileExistsError(f"Different manifest already exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
```

Place the matching processed reference scene at `data/gt/<task_id>/gt.blend` before running `eval/run_eval.py`. Model-visible task inputs belong under `data/tasks/<task_id>/` (`meta.json`, `views/{front,side,top}.png`, and `parts_labeled/<part_name>.png` for Visual Part Guidance). See [harness/prompts/README.md](../harness/prompts/README.md) for how guidance-specific prompts are assembled while keeping ground-truth geometry hidden from evaluated models.
