#!/usr/bin/env python3
"""对比源资产与当前 asset.blend 的 hide_render 状态（支持重命名映射），检查渲染可见性一致性。
用法: blender -b --factory-startup -noaudio --python compare_hidden.py -- \
    <source.blend> <asset.blend> <name_map.json>
name_map.json: {源对象名: 当前对象名}（已重命名对象按映射名查询，其余按原名查询）
stdout: MISMATCH_JSON=["源对象名", ...]（源资产中 hide_render=True 而当前为 False 的对象）
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
src_path, asset_path, map_path = argv[0], argv[1], argv[2]
with open(map_path, encoding="utf-8") as f:
    name_map = json.load(f)

bpy.ops.wm.open_mainfile(filepath=src_path)
src_hidden = {o.name for o in bpy.data.objects
              if o.type == "MESH" and o.data and len(o.data.vertices) > 0 and o.hide_render}

bpy.ops.wm.open_mainfile(filepath=asset_path)
cur_state = {o.name: o.hide_render for o in bpy.data.objects
             if o.type == "MESH" and o.data and len(o.data.vertices) > 0}

bad = []
for s in sorted(src_hidden):
    cur_name = name_map.get(s, s)
    if cur_state.get(cur_name) is False:  # 当前存在且未隐藏才算异常；不存在（被删）不算
        bad.append(s)
print("MISMATCH_JSON=" + json.dumps(bad, ensure_ascii=False))
