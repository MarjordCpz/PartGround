#!/usr/bin/env python3
"""无碰撞两阶段语义重命名：将指定 MESH 对象精确重命名为唯一目标语义名。
第一阶段将待改名 MESH 对象移至唯一临时名 __pg_tmp_<idx>__，避免新旧名互换碰撞；
若非网格辅助对象或隐藏辅助体占用目标名称，先将其改名为 <name>_helper；
第二阶段将目标 MESH 对象精确赋予请求名称，并输出 APPLIED_RENAMES_JSON 供上游校验。
用法: blender -b --factory-startup -noaudio --python rename_apply.py -- \
    <in.blend> <renames.json>
"""
import json
import os
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, renames_path = argv[0], argv[1]
with open(renames_path, encoding="utf-8") as f:
    renames = json.load(f)

if not isinstance(renames, dict):
    raise ValueError("renames.json must be a JSON object mapping old_name -> new_name")

target_values = list(renames.values())
if any(not isinstance(v, str) or not v.strip() for v in target_values):
    raise ValueError("All target semantic names must be non-empty strings")
if len(set(target_values)) != len(target_values):
    raise ValueError("Target semantic names in renames.json must be unique")

bpy.ops.wm.open_mainfile(filepath=blend_path)


def _is_helper_object(obj):
    obj_type = getattr(obj, "type", "MESH")
    if obj_type != "MESH":
        return True
    if getattr(obj, "hide_render", False):
        return True
    data = getattr(obj, "data", None)
    if data is not None and hasattr(data, "vertices") and hasattr(data, "polygons"):
        if len(data.vertices) < 3 or len(data.polygons) < 1:
            return True
    return False


existing = {o.name for o in bpy.data.objects}
reserved_targets = set(target_values)

# 阶段一：待重命名的目标 MESH 对象全部迁至唯一临时名
staged = []
staged_ids = set()
for idx, (old_name, new_name) in enumerate(renames.items()):
    obj = bpy.data.objects.get(old_name)
    if obj is None:
        raise KeyError(f"Object {old_name!r} not found in {blend_path}")
    if getattr(obj, "type", "MESH") != "MESH":
        raise ValueError(f"Object {old_name!r} has type {obj.type!r}, expected 'MESH'")
    tmp_name = f"__pg_tmp_{idx}__"
    suffix = 2
    while tmp_name in existing or tmp_name in reserved_targets:
        tmp_name = f"__pg_tmp_{idx}_{suffix}__"
        suffix += 1
    existing.discard(obj.name)
    obj.name = tmp_name
    existing.add(obj.name)
    staged.append((obj, old_name, new_name))
    staged_ids.add(id(obj))

# 清理占用目标语义名的非网格或隐藏辅助对象
for _, _, new_name in staged:
    blocker = bpy.data.objects.get(new_name)
    if blocker is None or id(blocker) in staged_ids:
        continue
    if not _is_helper_object(blocker):
        raise RuntimeError(
            f"Target name {new_name!r} collides with active mesh object {blocker.name!r}"
        )
    helper_name = f"{new_name}_helper"
    suffix = 2
    while helper_name in existing or helper_name in reserved_targets:
        helper_name = f"{new_name}_helper_{suffix}"
        suffix += 1
    existing.discard(blocker.name)
    blocker.name = helper_name
    existing.add(blocker.name)

# 阶段二：赋予精确的目标语义名并逐一核验
applied = {}
for obj, old_name, new_name in staged:
    existing.discard(obj.name)
    obj.name = new_name
    if obj.name != new_name:
        raise RuntimeError(
            f"Failed to assign exact name {new_name!r} to {old_name!r} (got {obj.name!r})"
        )
    existing.add(obj.name)
    applied[old_name] = obj.name

t0 = time.time()
try:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
except RuntimeError as e:
    if os.path.exists(blend_path) and os.path.getmtime(blend_path) >= t0 - 1:
        print("WARN save tolerated (pack errors):", str(e)[:200])
    else:
        raise
print("APPLIED_RENAMES_JSON=" + json.dumps(applied, ensure_ascii=False))
print(f"OK rename_apply {len(applied)}/{len(renames)} -> {blend_path}")
