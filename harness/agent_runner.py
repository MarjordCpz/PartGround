#!/usr/bin/env python3
"""Agent CLI reconstruction runner for Claude Code, Codex CLI, and Kimi Code.

Creates an isolated task workspace containing the authorized views, metadata,
TASK.md, and preview helper, invokes the selected CLI within the shared
wall-clock budget, and verifies the resulting script and scene artifact.

Usage: python3 agent_runner.py --task <task_dir> --model <model> --track <A1|A2> --out <out_dir> [--timeout 7200]
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from inputs import build_input_desc, input_images, write_public_meta, INPUT_PROTOCOL, GUIDANCE_NAMES
from protocol import WORKFLOWS, condition, write_contract, workflow_instruction
PROMPT_DIR = os.path.join(HERE, "prompts")

MODEL_CLI = {
    "claude": "claude",
    "gpt": "codex",
    "kimi": "kimi",
}

REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
BLEND_HEADERS = (b"BLENDER", b"\x1f\x8b", b"\x28\xb5\x2f\xfd")


def family_of(model):
    m = model.lower()
    for k in MODEL_CLI:
        if k in m:
            return k
    return "default"


def cli_of(model):
    return MODEL_CLI.get(family_of(model), "codex")


def cli_bin(name):
    """Resolve a public CLI using the caller's PATH."""
    return shutil.which(name) or name


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path, payload):
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _prepare_out_dir(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    scores_path = os.path.join(out_dir, "scores.json")
    if os.path.lexists(scores_path):
        if os.path.isfile(scores_path) and not os.path.islink(scores_path):
            prior_hash = _sha256_file(scores_path)[:12]
            backup = os.path.join(out_dir, f"scores.previous-{prior_hash}.json")
            if not os.path.exists(backup):
                os.replace(scores_path, backup)
            else:
                os.remove(scores_path)
        else:
            os.remove(scores_path)
    for prev_name in ("eval_error.json", "output.blend", "gen.py", "preview.png",
                      "workflow_events.jsonl", "workflow_status.json"):
        prev_path = os.path.join(out_dir, prev_name)
        if os.path.lexists(prev_path):
            os.remove(prev_path)
    shutil.rmtree(os.path.join(out_dir, "parts"), ignore_errors=True)


def verify_artifacts(ws, gen_blend, remaining_s):
    """Verify non-empty syntactically valid gen.py and non-empty readable output.blend."""
    gen_py = os.path.join(ws, "gen.py")
    if not os.path.isfile(gen_py) or os.path.getsize(gen_py) <= 0:
        return False
    try:
        with open(gen_py, "r", encoding="utf-8") as f:
            src = f.read()
        if not src.strip():
            return False
        ast.parse(src, filename=gen_py)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return False

    if not os.path.isfile(gen_blend) or os.path.getsize(gen_blend) <= 0:
        return False
    try:
        with open(gen_blend, "rb") as bf:
            header = bf.read(16)
    except OSError:
        return False

    is_blend_header = header.startswith(BLEND_HEADERS)
    require_blender = os.environ.get("PARTGROUND_REQUIRE_BLENDER_VERIFY") == "1"
    if require_blender and not is_blend_header:
        return False
    blender_bin = shutil.which("blender")
    if blender_bin and (is_blend_header or require_blender):
        if remaining_s <= 0:
            return False
        try:
            p = subprocess.run(
                [
                    blender_bin, "-b", "--factory-startup", "-noaudio",
                    gen_blend, "--python-exit-code", "1",
                    "--python-expr",
                    "import bpy, sys; sys.exit(0 if bpy.data.filepath and len(bpy.data.objects) >= 0 else 1)",
                ],
                cwd=ws,
                timeout=min(float(remaining_s), 120.0),
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return False
        return p.returncode == 0
    return True


AGENT_TASK = """# 任务：从参考图重建一个 3D 物体（Blender 4.2，程序化部件结构）

你是一个资深 3D 建模工程师。请在本目录中完成以下任务，**交付物是一个可以运行的 bpy 脚本和它产出的 output.blend**。

## 输入
{INPUT_DESC}

## 建模要求（严格执行）
1. 用 Blender **4.2** 的 bpy API 写一个 `gen.py`，在本目录运行
   `blender -b --factory-startup -noaudio --python gen.py` 后生成 `./output.blend`
   （保存用绝对路径或 `./output.blend` 均可，最后我们会检查本目录下的 output.blend）。
2. {PART_REQUIREMENT}
3. 每个部件创建**独立的 Principled BSDF 材质**并按部件真实材质赋参数
   （金属/木/塑料/布料/玻璃/陶瓷/橡胶…），不准全模型共用一个材质，不准只设视口颜色。
4. 米制单位、Z 轴向上、物体中心在原点、底部落在 z=0 地面。真实世界尺寸。
   **物体正面（front.png 所见的那个面）必须朝 +X 轴方向**
   （front.png 是从 +X 正方向朝原点拍摄的视图，side.png 从 +Y、top.png 从 +Z）。
5. 把物体 3-6 个关键总尺寸写成脚本顶部变量（如 TOTAL_HEIGHT），几何由它们参数化生成，禁止满篇 magic number。
6. 禁止访问网络、禁止读取本目录以外的文件、确定性输出（若用随机数必须固定种子）。

## 工作方式（省 token，勿过度迭代）
a. 先写初版 gen.py 并运行，阅读报错并修复，直到能产出 output.blend；
b. **最多做 {VISUAL_ROUNDS} 次视觉自查**：运行 `blender -b --factory-startup -noaudio --python-exit-code 1 --python preview.py -- output.blend preview.png`，
   查看 preview.png 并与参考图对比，每轮只修最明显的 1 处差异；整队共用预算，不允许私下额外渲染；
c. 完成后确保 `gen.py` 和 `output.blend` 都在本目录即可收尾。

## Blender 4.2 速查
- 图元: `bpy.ops.mesh.primitive_cube_add/cylinder_add(vertices,radius,depth)/uv_sphere_add/torus_add/cone_add(radius1,radius2,depth)/plane_add`
- 修改器: `bpy.ops.object.modifier_add(type='BEVEL'|'SUBSURF'|'MIRROR'|'ARRAY'|'SOLIDIFY'|'BOOLEAN')`，物体模式下 `bpy.ops.object.modifier_apply(modifier=...)`
- 材质: `m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value=(r,g,b,1); b.inputs["Metallic"].default_value=x; b.inputs["Roughness"].default_value=y; obj.data.materials.append(m)`
- 曲线（细杆/藤蔓）: 用 `bpy.data.curves.new(type='CURVE')` + spline + `data.bevel_depth`
- 变换后 `bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)`
- 保存: `bpy.ops.wm.save_as_mainfile(filepath="./output.blend", check_existing=False)`
"""


def write_preview_py(ws):
    shutil.copy(os.path.join(HERE, "protocol.py"), os.path.join(ws, "protocol.py"))
    src = '''import bpy, sys, math, os
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import claim_preview
argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
if len(argv) != 2:
    raise ValueError("Usage: blender ... --python preview.py -- output.blend preview.png")
blend, out = os.path.abspath(argv[0]), os.path.abspath(argv[1])
claim_preview(os.path.dirname(os.path.abspath(__file__)))
bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.threads_mode = 'FIXED'
scene.render.threads = 4
scene.render.resolution_x = scene.render.resolution_y = 800
scene.render.image_settings.file_format = 'PNG'
if not scene.world:
    scene.world = bpy.data.worlds.new("W")
scene.world.use_nodes = True
nt = scene.world.node_tree
bg = nt.nodes.get("Background") if nt else None
if bg is not None:
    bg.inputs[0].default_value = (0.75, 0.78, 0.82, 1)
    bg.inputs[1].default_value = 0.6
sun_d = bpy.data.lights.new("S",'SUN'); sun_d.energy=2.5
sun = bpy.data.objects.new("S", sun_d); scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(50),0,math.radians(30))
meshes = [o for o in scene.objects
          if o.type == "MESH" and not o.hide_render and o.data and len(o.data.vertices) > 0]
if not meshes:
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
pts = []
for o in meshes:
    for c in o.bound_box:
        pts.append(o.matrix_world @ Vector(c))
if not pts:
    raise RuntimeError("No mesh geometry found in scene")
xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
ctr = Vector(((min(xs)+max(xs))/2, (min(ys)+max(ys))/2, (min(zs)+max(zs))/2))
diag = max(math.sqrt((max(xs)-min(xs))**2 + (max(ys)-min(ys))**2 + (max(zs)-min(zs))**2), 1e-6)
dist = diag * 1.6
cam_d = bpy.data.cameras.new("C"); cam_d.lens = 50
cam_d.clip_start = max(dist * 0.005, 1e-5)
cam_d.clip_end = max(dist * 50.0, 100.0)
cam = bpy.data.objects.new("C", cam_d); scene.collection.objects.link(cam); scene.camera = cam
az, el = math.radians(45), math.radians(30)
cam.location = ctr + Vector((math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el))) * dist
cam.rotation_euler = (ctr-cam.location).to_track_quat('-Z','Y').to_euler()
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
_img = bpy.data.images.load(out)
_px = _img.pixels[:]
_s = _px[::97]
_m = sum(_s)/len(_s)
_std = (sum((v-_m)**2 for v in _s)/len(_s))**0.5
print(f"PREVIEW_QC mean={_m:.3f} std={_std:.3f}" + (" BLANK_SUSPECT" if _std < 0.01 else ""))
'''
    with open(os.path.join(ws, "preview.py"), "w", encoding="utf-8") as f:
        f.write(src)


def build_task_prompt(task_dir, track, meta, config):
    desc, req = build_input_desc(task_dir, track, meta)
    return (AGENT_TASK.replace("{INPUT_DESC}", desc).replace("{PART_REQUIREMENT}", req)
            .replace("{VISUAL_ROUNDS}", str(config["max_visual_reviews"]))
            + workflow_instruction(config))


def _prepare_agent_homes(cli, model, ws, reasoning_effort=None):
    """Create per-job homes from explicitly supplied configuration files only.

    PARTGROUND_CODEX_CONFIG and PARTGROUND_KIMI_CONFIG may name caller-owned
    config.toml files. No home-directory configuration or credential search is
    performed. Credentials can be supplied through the CLI's normal environment.
    """
    if cli not in ("codex", "kimi"):
        return {}
    home = os.path.join(ws, f"{cli}_home")
    os.makedirs(home, mode=0o700, exist_ok=True)
    os.chmod(home, 0o700)
    config_var = f"PARTGROUND_{cli.upper()}_CONFIG"
    source = os.environ.get(config_var)
    content = ""
    if source:
        with open(os.path.abspath(os.path.expanduser(source)), encoding="utf-8") as f:
            content = f.read()
    if cli == "kimi" and reasoning_effort:
        import re
        section = re.search(r"(?m)^\[thinking\]\s*$", content)
        value = f'effort = "{reasoning_effort}"'
        if section:
            end = content.find("\n[", section.end())
            end = len(content) if end < 0 else end
            text = content[section.start():end]
            if re.search(r"(?m)^effort\s*=", text):
                text = re.sub(r"(?m)^effort\s*=\s*.*$", value, text, count=1)
            else:
                text = text.rstrip("\n") + "\n" + value + "\n"
            content = content[:section.start()] + text + content[end:]
        else:
            content += "\n[thinking]\n" + value + "\n"
    if content:
        destination = os.path.join(home, "config.toml")
        with open(destination, "w", encoding="utf-8") as f:
            f.write(content)
        os.chmod(destination, 0o600)
    return {"CODEX_HOME" if cli == "codex" else "KIMI_CODE_HOME": home}


def _run_cli_process(cmd, *, timeout, **kwargs):
    """Stop the CLI's process group on timeout, including ordinary child tools."""
    with subprocess.Popen(cmd, start_new_session=(os.name == "posix"), **kwargs) as process:
        try:
            process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.communicate()
            raise
        return subprocess.CompletedProcess(cmd, process.returncode)


def run_cli(cli, model, ws, prompt_file, timeout, log_file, env_extra=None, reasoning_effort=None):
    with open(log_file, "w", encoding="utf-8") as lg:
        try:
            env = dict(os.environ)
            if env_extra:
                env.update(env_extra)
            if cli == "claude":
                env["ANTHROPIC_MODEL"] = model
                cmd = [cli_bin("claude"), "-p", f"请阅读 {os.path.basename(prompt_file)} 并完成其中的任务。",
                       "--dangerously-skip-permissions", "--model", model,
                       "--output-format", "text"]
                if reasoning_effort:
                    cmd += ["--effort", reasoning_effort]
                p = _run_cli_process(cmd, cwd=ws, timeout=timeout, stdout=lg, stderr=subprocess.STDOUT, env=env)
            elif cli == "codex":
                imgs = []
                for im in ("front.png", "side.png", "top.png"):
                    if os.path.exists(os.path.join(ws, im)):
                        imgs += ["-i", os.path.join(ws, im)]
                pl = os.path.join(ws, "parts_labeled")
                if os.path.isdir(pl):
                    for fn in sorted(os.listdir(pl)):
                        if fn.endswith(".png"):
                            imgs += ["-i", os.path.join(pl, fn)]
                cmd = [cli_bin("codex"), "exec", "--skip-git-repo-check",
                       "--dangerously-bypass-approvals-and-sandbox",
                       "-m", model, "-C", ws]
                if reasoning_effort:
                    cmd += ["-c", f'model_reasoning_effort="{reasoning_effort}"']
                cmd += imgs + ["-"]
                with open(prompt_file, encoding="utf-8") as pf:
                    p = _run_cli_process(cmd, cwd=ws, timeout=timeout, stdout=lg,
                                         stderr=subprocess.STDOUT, stdin=pf, env=env)
            elif cli == "kimi":
                cmd = [cli_bin("kimi"), "-p", f"请阅读 {os.path.basename(prompt_file)} 并完成其中的任务。",
                       "-m", model]
                p = _run_cli_process(cmd, cwd=ws, timeout=timeout, stdout=lg, stderr=subprocess.STDOUT, env=env)
            else:
                raise RuntimeError(f"unknown cli {cli}")
            return p.returncode
        except subprocess.TimeoutExpired:
            lg.write(f"\nTIMEOUT after {timeout}s\n")
            return -1


def _write_parts_labeled(task_dir, meta, ws):
    """Copy labeled part close-up images for Visual Part Guidance (A2)."""
    src_dir = os.path.join(task_dir, "parts_labeled")
    if not os.path.isdir(src_dir):
        return
    dst_dir = os.path.join(ws, "parts_labeled")
    os.makedirs(dst_dir, exist_ok=True)
    for name in sorted(p["name"] for p in meta.get("parts", [])):
        src = os.path.join(src_dir, name + ".png")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(dst_dir, name + ".png"))


def run_task(task_dir, model, track, out_dir, timeout=7200, cli=None, reasoning_effort=None,
             workflow="baseline", visual_rounds=1, max_workers=None):
    started_at, started_clock = time.time(), time.monotonic()
    if timeout <= 0 or timeout > 7200:
        raise ValueError("Agent wall-clock limit must be in (0, 7200] seconds")
    config = condition(workflow, visual_rounds, max_workers)
    if cli is not None and cli not in MODEL_CLI.values():
        raise ValueError(f"Unsupported CLI: {cli}")
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"Unsupported reasoning effort: {reasoning_effort}")
    if track not in GUIDANCE_NAMES:
        raise ValueError(f"Unknown guidance setting: {track}")

    run_id = uuid.uuid4().hex
    _prepare_out_dir(out_dir)
    resolved_cli = cli or cli_of(model)
    log = {
        "run_id": run_id,
        "status": "running",
        "success": False,
        "cli_completed": False,
        "artifact_present": False,
        "artifact_sha256": None,
        "task": os.path.abspath(task_dir),
        "task_id": os.path.basename(os.path.normpath(task_dir)),
        "model": model,
        "track": track,
        "cli": resolved_cli,
        "workspace": None,
        "t0": started_at,
        "execution_track": "agent",
        "input_protocol": INPUT_PROTOCOL,
        "guidance": GUIDANCE_NAMES[track],
        "reasoning_effort": reasoning_effort,
        "requested_protocol": None,
        "protocol_verified": False,
        "total_tokens": None,
        "usage_status": "not_available_from_generic_cli",
    }
    log_path = os.path.join(out_dir, "run_log.json")
    _write_json_atomic(log_path, log)

    try:
        ws = tempfile.mkdtemp(prefix=f"workspace_{track}_", dir=os.path.abspath(out_dir))
        log["workspace"] = ws
        for view in ("front", "side", "top"):
            src = os.path.join(task_dir, "views", view + ".png")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(ws, view + ".png"))
        with open(os.path.join(task_dir, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        input_images(task_dir, track, meta)
        write_public_meta(os.path.join(ws, "meta.json"), meta, track)
        if track == "A2":
            _write_parts_labeled(task_dir, meta, ws)
        contract = write_contract(ws, os.path.basename(os.path.normpath(task_dir)),
                                  [p["name"] for p in meta["parts"]], config, model=model,
                                  reasoning_effort=reasoning_effort, timeout=timeout, started_at=started_at)
        log["requested_protocol"] = contract
        task_md = build_task_prompt(task_dir, track, meta, config)
        with open(os.path.join(ws, "TASK.md"), "w", encoding="utf-8") as f:
            f.write(task_md)
        write_preview_py(ws)
        shutil.copy(os.path.join(ws, "TASK.md"), os.path.join(out_dir, "prompt.md"))
        shutil.copy(os.path.join(ws, "meta.json"), os.path.join(out_dir, "input_meta.json"))
        shutil.copy(os.path.join(ws, "task_contract.json"), os.path.join(out_dir, "task_contract.json"))

        env_extra = _prepare_agent_homes(resolved_cli, model, ws, reasoning_effort)
        remaining = timeout - (time.monotonic() - started_clock)
        rc = -1 if remaining <= 0 else run_cli(
            resolved_cli, model, ws, os.path.join(ws, "TASK.md"), remaining,
            os.path.join(out_dir, "agent_stdout.log"), env_extra=env_extra, reasoning_effort=reasoning_effort)
        log["returncode"] = rc

        gen_blend = os.path.join(ws, "output.blend")
        gen_py = os.path.join(ws, "gen.py")
        elapsed_after_cli = time.monotonic() - started_clock
        completed_in_time = elapsed_after_cli <= timeout
        cli_completed = rc == 0 and completed_in_time
        artifact_present = (
            os.path.isfile(gen_blend) and os.path.getsize(gen_blend) > 0
            and os.path.isfile(gen_py) and os.path.getsize(gen_py) > 0
        )
        verified = verify_artifacts(ws, gen_blend, timeout - elapsed_after_cli) if cli_completed else False

        log["wall_s"] = round(time.monotonic() - started_clock, 3)
        completed_in_time = completed_in_time and (log["wall_s"] <= timeout)
        log["completed_in_time"] = completed_in_time
        log["cli_completed"] = cli_completed
        log["artifact_present"] = artifact_present

        ok = bool(cli_completed and verified and completed_in_time)
        budget_dir = os.path.join(ws, ".preview_budget")
        log["helper_preview_attempts"] = len(os.listdir(budget_dir)) if os.path.isdir(budget_dir) else 0

        for fn in ("gen.py", "preview.png", "workflow_events.jsonl", "workflow_status.json"):
            src = os.path.join(ws, fn)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(out_dir, fn))

        status_path = os.path.join(ws, "workflow_status.json")
        if os.path.isfile(status_path):
            try:
                with open(status_path, encoding="utf-8") as sf:
                    status = json.load(sf)
                log["reported_workflow_status"] = status
                if status.get("status") == "unsupported":
                    ok = False
            except (ValueError, AttributeError):
                log["workflow_status_error"] = "invalid workflow_status.json"

        if ok:
            dst_blend = os.path.join(out_dir, "output.blend")
            shutil.copy(gen_blend, dst_blend)
            log["artifact_sha256"] = _sha256_file(dst_blend)
        log["success"] = ok
        log["status"] = "succeeded" if ok else "failed"
        _write_json_atomic(log_path, log)
        return ok
    except BaseException as exc:
        log["status"] = "failed"
        log["success"] = False
        log["error"] = f"{type(exc).__name__}: {exc}"
        log["wall_s"] = round(time.monotonic() - started_clock, 3)
        _write_json_atomic(log_path, log)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--track", choices=["A1", "A2"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--cli", choices=sorted(set(MODEL_CLI.values())),
                    help="CLI to use; default is inferred from the model name")
    ap.add_argument("--reasoning-effort", choices=REASONING_EFFORTS,
                    help="Explicit effort; otherwise preserve caller/CLI defaults")
    ap.add_argument("--workflow", choices=WORKFLOWS, default="baseline")
    ap.add_argument("--visual-rounds", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--max-workers", type=int, help="Explicit parallel-builder concurrency cap")
    a = ap.parse_args()
    ok = run_task(a.task, a.model, a.track, a.out, a.timeout, a.cli, a.reasoning_effort,
                  a.workflow, a.visual_rounds, a.max_workers)
    print("SUCCESS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
