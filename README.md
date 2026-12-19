# PartGround

Official code and benchmark metadata for **PartGround: Benchmarking, Analyzing, and Improving VLM-Based 3D Generation** (ICLR 2027).

## Repository structure

| Directory | Purpose |
| --- | --- |
| `pipeline/` | Source-asset filtering, upright/front orientation, human-verified part naming, rig-widget cleanup, rendering, and quality checks |
| `harness/` | Prompt assembly, single-call VLM inference, and iterative CLI-agent execution |
| `eval/` | Shared whole-object rigid alignment and deterministic whole-object, part-level, material, and relational evaluation |
| `viewer/` | Local inspection utility (`viewer/server.py`, default port `8902`) for task inputs and reconstruction results |
| `skills/partground-multi-agent/` | Reusable multi-agent Blender modeling workflow with shared planning, parallel part builders, and independent visual review |
| `benchmark_data/` | Reference GT manifest archive, full benchmark and 185-object agent subset task IDs, metadata index, and **BlenderKit** asset instructions |

## Environment setup

Use Python 3.10 or later and install the Python dependencies:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Install **Blender 4.2** separately and ensure `blender` is available on `PATH` (or set `BLENDER` / `PARTGROUND_BLENDER` for preprocessing). Run commands from this root directory, for example `python harness/make_jobs_v2.py --help`.

## Data layout and execution tracks

Source 3D assets originate from the [official BlenderKit model library](https://www.blenderkit.com/?query=category_subtree:model+order:-created) via the [BlenderKit add-on](https://www.blenderkit.com/get-blenderkit/). Each manifest records its provenance identifier (`blendkit://object/<asset_id>/file/blend_<file_id>.blend`); see [benchmark_data/README.md](benchmark_data/README.md) for unpacking reference manifests, [pipeline/README.md](pipeline/README.md) for data preprocessing, and [harness/README.md](harness/README.md) for API and CLI configuration.

Expected local directory structure:

```text
data/
  tasks/<task_id>/
    asset.blend
    meta.json
    views/
      front.png
      side.png
      top.png
    parts_labeled/
      <part_name>.png
  gt/<task_id>/
    gt.blend
    manifest.json
```

PartGround supports two execution tracks and two part-guidance settings:
- **Execution tracks:** `harness/run_agent.py` evaluates single-call program generation (`benchmark_data/task_ids.txt`), and `harness/agent_runner.py` evaluates iterative CLI agents (`benchmark_data/agent_subset_ids.txt`).
- **Part-guidance settings:** `A1` (*Textual Part Guidance*) pairs the three overall views and target part names with textual material and approximate dimension hints; `A2` (*Visual Part Guidance*) replaces textual hints with isolated part close-ups and whole-object location insets (`parts_labeled/<part_name>.png`). See [harness/prompts/README.md](harness/prompts/README.md) for prompt construction details.

For local visual inspection of tasks and generated reconstructions, run `python viewer/server.py` (listening on port `8902` by default).

## Evaluation

### Single-task evaluation

Given a reference directory (`manifest.json` + `gt.blend`) and a generated Blender scene:

```sh
python eval/run_eval.py \
  --gt-dir data/gt/TASK_ID \
  --gen-blend /path/to/output.blend \
  --out /path/to/scores.json
```

`eval/run_eval.py` normalizes object scale to the reference bounding-box diagonal $D$, estimates a single whole-object rigid transformation $T$, and applies $T$ unchanged to all predicted parts before computing:
- **Whole-object geometry:** Voxel `IoU` ($D/64$ surface occupancy with 1-voxel dilation) and symmetric surface Chamfer distance (`CD`, in metres).
- **In-situ part geometry and completeness:** Mean matched-part overlap (`SQ`), `Part-F1` across thresholds $\tau \in \{0.10, 0.25, 0.50, 0.75\}$ (primary `Part-F1@0.50`), and their four-threshold mean `mPart-F1`.
- **Part material fidelity (`B_material`):** Matched-part score (equally weighted across valid parts) combining complete CIEDE2000 base-color error under D65 CIELAB, log roughness error, and metallicity error, with symmetric 128px texture reduction.
- **Inter-part spatial relations:** Pairwise relative layout (`ΔAUC`), reference-calibrated excess interpenetration (`ExPen`), and symmetric surface-sampled contact consistency (`ContactF-AUC`, protocol `contact_v2`, drawing 1,500 deterministic area-weighted surface samples per part with `seed=0` across $\eta \in \{0.0025, 0.005, 0.01\}$ on tasks with $|E_G(0.005D)| \ge 5$).

### Batch evaluation and leaderboard aggregation

`eval/run_eval_v2_watch.py` evaluates completed runs across 16 concurrent processes by default (compatible with both 3-level `<runs-root>/<model>/<task>/<track>/` and 4-level `<runs-root>/<model>/<condition>/<task>/<track>/` directory layouts) and writes `leaderboard.json` and `LEADERBOARD.md`, reporting execution rate, the 8 primary metrics (median `CD` and mean `IoU`, `SQ`, `Part-F1@0.50`, `B_material`, `ΔAUC`, `ExPen`, and `ContactF-AUC`), and four-threshold `Part-F1` (`@0.10`, `@0.25`, `@0.50`, `@0.75`) alongside `mPart-F1`. Pass `--rescore` to recompute scores for existing output directories under the current evaluation protocol:

```sh
python eval/run_eval_v2_watch.py \
  --ids benchmark_data/agent_subset_ids.txt \
  --runs-root /path/to/runs \
  --once
```

### Paired bootstrap confidence intervals

`eval/paired_bootstrap.py` computes object-level paired differences and percentile 95% confidence intervals (difference of condition medians for `CD` and differences of means for all other primary metrics, plus optional paired Wilcoxon signed-rank tests) over jointly valid tasks:

```sh
python eval/paired_bootstrap.py \
  --baseline /path/to/baseline \
  --variant /path/to/variant \
  --track A2 \
  --ids benchmark_data/agent_subset_ids.txt \
  --output paired.json \
  --resamples 10000 \
  --seed 0 \
  --wilcoxon
```

## Offline unit tests

Run the synthetic unit-test suites from the repository root without external model calls or Blender rendering:

```sh
python -B -m unittest discover -s pipeline -p 'test_*.py' -v
python -B -m unittest discover -s harness -p 'test_*.py' -v
python -B -m unittest discover -s eval -p 'test_*.py' -v
python -B -m unittest discover -s viewer -p 'test_*.py' -v
python -B eval/test_headline.py
```

Execute untrusted or model-generated Blender scripts inside an isolated workspace.

## Citation

```bibtex
@inproceedings{cao2027partground,
  title     = {PartGround: Benchmarking, Analyzing, and Improving VLM-Based 3D Generation},
  author    = {Peizhou Cao and Xinyu Lian and Weixin Li},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
