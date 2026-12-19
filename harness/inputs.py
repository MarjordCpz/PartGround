"""Shared, allowlisted task evidence for both PartGround execution tracks."""
import json
from pathlib import Path

INPUT_PROTOCOL = "partground-guidance-v1"
GUIDANCE_NAMES = {"A1": "Textual Part Guidance", "A2": "Visual Part Guidance"}
VIEWS = ("front", "side", "top")


def public_meta(meta, track):
    if track not in GUIDANCE_NAMES:
        raise ValueError(f"Unknown guidance setting: {track}")
    parts = []
    for part in meta["parts"]:
        # Whitelist: never expose source paths, hidden geometry, pose, etc.
        entry = {"name": part["name"]}
        if track == "A1":
            for field in ("materials", "dims"):
                if field in part:
                    entry[field] = part[field]
        parts.append(entry)
    if not parts or len({p['name'] for p in parts}) != len(parts):
        raise ValueError("Part specification must contain unique names")
    for part in parts:
        if not part['name'] or Path(part['name']).name != part['name'] or part['name'] in ('.', '..'):
            raise ValueError("Part name must be a valid image filename stem")
    return {"input_protocol": INPUT_PROTOCOL, "guidance": GUIDANCE_NAMES[track], "parts": parts}


def _fmt_dim(value):
    d = float(value)
    return f"{d:.3f}" if 0 < d < 0.01 else f"{d:.2f}"


def build_input_desc(task_dir, track, meta):
    meta = public_meta(meta, track)
    views = ("- `front.png` / `side.png` / `top.png`：目标物体的三视图"
             "（分别从 +X 正前方、+Y 侧方、+Z 顶部朝原点拍摄）。")
    lines = []
    for i, part in enumerate(meta['parts'], 1):
        hints = []
        if part.get('materials'):
            hints.append("材质参考: " + ", ".join(str(m) for m in part['materials']))
        if part.get('dims') and max(part['dims']) > 0:
            dims_str = " × ".join(_fmt_dim(d) for d in part['dims'])
            hints.append(f"约 {dims_str} m")
        lines.append(f"  {i}. `{part['name']}`" + (" — " + "；".join(hints) if hints else ""))
    desc = views + "\n- 部件规范（必须按此分解并命名）：\n" + "\n".join(lines)
    if track == "A2":
        desc += ("\n- `parts_labeled/`：每个部件一张 `<部件名>.png`，包含具名部件特写"
                 "和整体定位小图。请结合三视图理解部件细节及装配位置。"
                 "本设置仅提供名称和图像，不提供文字材质或尺寸提示。")
    requirement = "每个规范部件一个独立 mesh 对象，名称完全一致；部件数量与规范一致。"
    return desc, requirement


def input_images(task_dir, track, meta):
    """Require every authorized view; do not silently score a reduced input."""
    meta = public_meta(meta, track)
    root = Path(task_dir)
    paths = [root / 'views' / f'{view}.png' for view in VIEWS]
    if track == 'A2':
        paths += [root / 'parts_labeled' / f"{part['name']}.png" for part in meta['parts']]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing task images: " + ", ".join(missing))
    return paths


def write_public_meta(path, meta, track):
    Path(path).write_text(json.dumps(public_meta(meta, track), ensure_ascii=False, indent=2), encoding='utf-8')
