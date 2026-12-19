# Reconstruction Prompts

Ground-truth task records store structured part annotations derived from curated BlenderKit assets. The harness filters those records through an explicit allowlist in [inputs.py](../inputs.py) so both the single-call VLM track and the iterative agent track receive identical task evidence under each part-guidance setting.

## Part-guidance settings

| Guidance | Code | Supplied text | Supplied images |
| --- | --- | --- | --- |
| Textual Part Guidance | `A1` | Exact part names, complete per-part material-name hints, and three-axis approximate bounding-box dimension hints (`dx × dy × dz m`) | Overall `front.png`, `side.png`, and `top.png` views |
| Visual Part Guidance | `A2` | Exact part names | Overall `front.png`, `side.png`, and `top.png` views plus one `parts_labeled/<part_name>.png` close-up with whole-object location inset per part |

Visual Part Guidance omits textual material and dimension hints. `A1` and `A2` specify the input guidance setting independently of the execution track (single-call VLM vs. agent).

`inputs.public_meta` exposes only the permitted fields (`name` in both settings, plus `materials` and `dims` in `A1`). Source asset paths, part centers, exact bounding-box coordinates, contact graphs, symmetry records, and full PBR parameter dictionaries are never included in model inputs. Exact part names are preserved verbatim because evaluation matches predicted meshes to reference parts by name.

## Templates and prompt assembly

- Single-call Textual Part Guidance template: [task_a1.md](task_a1.md)
- Single-call Visual Part Guidance template: [task_a2.md](task_a2.md)
- Agent task template: `AGENT_TASK` in [agent_runner.py](../agent_runner.py), combined with `workflow_instruction` in [protocol.py](../protocol.py)
- Shared input description, metadata allowlist, and image verification: [inputs.py](../inputs.py)

`build_input_desc` produces `{INPUT_DESC}` and `{PART_REQUIREMENT}`. In `A1`, every material name listed on a part is included and three-axis dimensions are formatted in meters (using millimeter precision `0.001 m` for sub-centimeter axes `< 0.01 m` and `0.01 m` precision otherwise). In the single-call track, [run_agent.py](../run_agent.py) instantiates the template and attaches images in fixed order (`front`, `side`, `top`, followed by `parts_labeled/<part_name>.png` in `A2`). In the agent track, [agent_runner.py](../agent_runner.py) populates `TASK.md`, `meta.json`, `task_contract.json`, and `preview.py` inside the workspace according to the selected `--workflow` and `--visual-rounds` configuration.

## Previewing prompts from a manifest record

After unpacking the [ground-truth metadata archive](../../benchmark_data/README.md), you can inspect the instantiated prompt text for any record without invoking a model or Blender:

```python
from pathlib import Path
import json
import sys

sys.path.insert(0, "harness")
from inputs import build_input_desc, public_meta
from run_agent import load_template

record_path = next(iter(sorted(Path("data/gt_manifest").glob("*.json"))))
record = json.loads(record_path.read_text(encoding="utf-8"))
track = "A1"  # Use "A2" for Visual Part Guidance.
visible_meta = public_meta(record, track)
input_desc, requirement = build_input_desc("", track, visible_meta)
prompt = (load_template(track)
          .replace("{INPUT_DESC}", input_desc)
          .replace("{PART_REQUIREMENT}", requirement))
Path("data/prompt_preview.md").write_text(prompt, encoding="utf-8")
```

During actual runs, the harness writes the instantiated `prompt.md` and allowlisted `input_meta.json` into the run output directory alongside `run_log.json`.
