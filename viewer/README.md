# PartGround Viewer

The viewer is a zero-dependency Python standard-library HTTP server for inspecting local PartGround tasks, reconstruction prompts, and scored evaluation runs. The static interface has no external JavaScript dependencies and embeds no experiment data.

Run from the repository root:

```bash
python3 viewer/server.py --port 8902 --runs-root runs
```

Open `http://127.0.0.1:8902` (default port `8902`). By default the server binds to `127.0.0.1`; pass `--host` only when another local interface is explicitly required. `--root` overrides the project root directory containing `data/` and `--runs-root`, and `--evaluation-protocol` selects the required `evaluation_protocol` identifier (defaulting to `EVALUATION_VERSION` in `eval/evaluation_protocol.py`).

## Directory layouts and aggregation

- **Tasks:** reads `data/tasks/<task_id>/` (`meta.json`, `views/{front,side,top}.png`, and `parts_labeled/<part_name>.png`) and optional display metadata in `data/taskset.json`.
- **Runs:** scans `--runs-root` across both 3-level (`<runs-root>/<model>/<task_id>/<A1|A2>/`) and 4-level (`<runs-root>/<model>/<condition>/<task_id>/<A1|A2>/`) layouts without descending into internal `workspace_*` directories.
- **Prompt preview:** renders `A1` (`Textual Part Guidance`: three overall views plus exact part names, material hints, and three-axis approximate dimension hints) and `A2` (`Visual Part Guidance`: three overall views plus exact part names and labeled part close-ups with whole-object location insets) directly through `harness/agent_runner.py` and `harness/protocol.py`.
- **Leaderboard aggregation:** filters runs to successful executions (`run_log.json` with `success == true`) whose `scores.json` matches `--evaluation-protocol`, contains no error, and passes `run_id` and `output.blend` SHA-256 provenance checks, reporting the **median** for Chamfer distance (`chamfer`) and the **mean** for all other reconstruction metrics.

Run the offline security, aggregation, and prompt-rendering regression suite from the repository root with:

```bash
python3 -B -m unittest discover -s viewer
```
