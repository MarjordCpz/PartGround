# PartGround Harness

The harness executes PartGround reconstruction tasks across both the single-call VLM track and the iterative agent track. It requires a task dataset directory, Blender 4.2 on `PATH`, and an OpenAI-compatible model endpoint or authenticated coding-agent CLI. The repository includes the [ground-truth metadata export](../benchmark_data/README.md) derived from BlenderKit assets; rendered task images, reference `.blend` scenes, credentials, and provider configurations are supplied separately. See the [prompt guide](prompts/README.md) for the allowlisted task metadata and prompt construction rules.

## Single-call VLM execution

Set `OPENAI_API_KEY` in the environment. `OPENAI_BASE_URL` defaults to the standard OpenAI API base URL and can be pointed to any OpenAI-compatible chat completions endpoint. The client reads credentials exclusively from environment variables and omits raw HTTP error bodies from logs.

```sh
python3 harness/run_agent.py --task data/tasks/TASK_ID --model MODEL_ID \
  --track A2 --out runs/example --reasoning-effort high
```

`run_agent.py` sends one multimodal prompt, extracts the returned Python program (`python`, `python3`, `py`, or plain fenced blocks), and executes it once headlessly in Blender with `--python-exit-code 1` and no error-feedback retries. Requests allocate up to 65,536 output tokens with a 7,200-second per-request timeout and up to 8 exponential-backoff retries on transient transport or rate-limit errors (`429`, `500`, `502`, `503`, `504`). GPT-family models default to `high` reasoning effort unless overridden via `--reasoning-effort`. Each invocation assigns a unique `run_id`, archives any pre-existing `scores.json` in `--out` to `scores.previous-<sha256[:12]>.json`, initializes `run_log.json` before input validation, and records the requested `reasoning_effort`, the `effective_reasoning_effort` sent to the endpoint, and the `artifact_sha256` digest of `output.blend`.

## Agent execution and workflow ablations

Install a supported CLI (`codex`, `claude`, or `kimi`) on `PATH` and provide authentication through its standard environment or an explicit configuration file. Model identifiers pass through unchanged. `--cli` selects the CLI explicitly; otherwise names containing `claude`, `gpt`, or `kimi` route to the matching CLI, defaulting to `codex`.

```sh
python3 harness/agent_runner.py --task data/tasks/TASK_ID --model MODEL_ID \
  --cli codex --track A2 --out runs/example --reasoning-effort high
```

For Codex and Kimi, the runner creates a private per-job configuration home (`CODEX_HOME` or `KIMI_CODE_HOME`) and copies a configuration file only when explicitly specified:

| Environment variable | Meaning |
| --- | --- |
| `PARTGROUND_CODEX_CONFIG` | Path to a caller-supplied Codex `config.toml` |
| `PARTGROUND_KIMI_CONFIG` | Path to a caller-supplied Kimi `config.toml` |

`--reasoning-effort` (`low`, `medium`, `high`, `xhigh`, or `max`) maps to Codex `model_reasoning_effort`, Claude `--effort`, or Kimi `[thinking].effort`. Codex invocations include `--skip-git-repo-check` so isolated `mkdtemp` workspaces run cleanly outside Git repositories.

Each agent run operates within a shared 7,200-second wall-clock budget measured from task initialization through final artifact verification. On timeout, the runner terminates the CLI process group. Before marking `success: true` in `run_log.json`, `verify_artifacts` confirms that `gen.py` is non-empty and passes `ast.parse` syntax validation, `output.blend` is non-empty, and (when `blender` is available for `.blend` outputs) the saved scene opens cleanly in headless Blender within the remaining budget. `run_log.json` records `run_id`, `cli_completed`, `artifact_present`, `artifact_sha256`, `helper_preview_attempts`, and `success`.

### Multi-agent workflow ablations and extended single-agent control

`--workflow` selects among the five coordination configurations evaluated in the paper:

| `--workflow` | Shared plan | Parallel builders | Fresh review |
| --- | --- | --- | --- |
| `baseline` (default) | no | no | no |
| `shared-plan` | yes | no | no |
| `plan-parallel` | yes | yes | no |
| `plan-review` | yes | no | yes |
| `full-skill` | yes | yes | yes |

Parallel builder configurations (`plan-parallel` and `full-skill`) require an explicit `--max-workers N` (`N >= 2`). All skill workflows install `skills/partground-multi-agent` and `task_contract.json` into the workspace, enforce identical model and reasoning settings across coordinator, builders, and reviewer, and share a single whole-object preview and targeted revision through the atomic budget counter in `preview.py`.

```sh
python3 harness/agent_runner.py --task data/tasks/TASK_ID --model MODEL_ID \
  --cli codex --track A2 --out runs/full-skill --reasoning-effort high \
  --workflow full-skill --max-workers 3
```

For the extended single-agent control (relaxing closed-loop visual self-revision up to three render-and-revise rounds under `--workflow baseline`), pass `--visual-rounds 3`:

```sh
python3 harness/agent_runner.py --task data/tasks/TASK_ID --model MODEL_ID \
  --cli codex --track A2 --out runs/extended-control --reasoning-effort high \
  --workflow baseline --visual-rounds 3
```

## Batch scheduling

Generate a JSONL job manifest from a task ID list and run it with `run_batch.py`:

```sh
python3 harness/make_jobs_v2.py --ids benchmark_data/agent_subset_ids.txt --models MODEL_ID \
  --tasks-root data/tasks --mode agent --reasoning-effort high --out jobs.jsonl
python3 harness/run_batch.py --jobs jobs.jsonl --workers 6
```

`benchmark_data/agent_subset_ids.txt` (185-object agent subset) and `benchmark_data/task_ids.txt` (full benchmark) list one task ID per line. Job entries record `model`, `task`, `track`, `mode`, `cli`, `reasoning_effort`, `workflow`, `visual_rounds`, `max_workers`, `timeout`, and `out`. Each job runs at most once without resetting its wall-clock or preview budget on failure. `skip_done` reuses a completed output directory only when `run_log.json` reports `success: true`, the canonical `task` path, model, guidance track, reasoning effort, execution mode, and workflow contract (including `skill_sha256` for skill workflows) all match, and `output.blend` is non-empty and matches the recorded `artifact_sha256`.

Single-call batches use separate stage semaphores (`--api-workers 8` per model/effort/guidance configuration and `--blender-workers 6` across Blender executions) so Blender execution never holds an API concurrency slot. `--task-workers` (`--workers` alias) bounds total tasks in flight.

## Harbor task export

Export PartGround tasks to Harbor task directories with `make_harbor_tasks.py`:

```sh
python3 harness/make_harbor_tasks.py --ids benchmark_data/agent_subset_ids.txt \
  --data-root data --reference-root reference_solutions --out harbor_export
```

`--data-root` must contain `tasks/TASK_ID/` and `gt/TASK_ID/`, and `--reference-root` must contain `TASK_ID/A1/gen.py` and `TASK_ID/A2/gen.py`. `--eval-root` defaults to `eval/`, and `--metadata` optionally supplies display fields (`id`, `name`, `cat`, `tier`, `group`). Each exported task packages the allowlisted inputs, `preview.py`, `task_contract.json`, `solve.sh` (with `--python-exit-code 1`), and `test.sh` scoring the eight reconstruction metrics (`iou_global`, `chamfer`, `SQ`, `part_f1@iou0.5`, `B_material`, `delta_auc`, `expen_mean`, `contact_f_auc`) alongside correspondence diagnostics.

Generated Dockerfiles accept the following build arguments:

| Build argument | Default |
| --- | --- |
| `BASE_IMAGE` | `ubuntu:24.04` |
| `BLENDER_VERSION` | `4.2.22` |
| `BLENDER_RELEASE_URL` | `https://download.blender.org/release/Blender4.2` |
| `PIP_INDEX_URL` | `https://pypi.org/simple` |

Run the offline unit test suite without network access, Docker, or Blender:

```sh
python3 -B -m unittest discover -s harness -p 'test_*.py'
```
