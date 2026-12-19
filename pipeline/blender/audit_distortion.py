#!/usr/bin/env python3
"""畸变审计：对比源资产与 asset.blend 每个对象的尺寸（排序后的世界包围盒尺寸三元组）。
刚体旋转不改变排序后的 dims；剪切/拉伸会。映射：meta.json parts 的 source_name↔name。
用法: blender -b --factory-startup -noaudio --python audit_distortion.py -- \
    <source.blend> <asset.blend> <name_map.json>
name_map.json: {源对象名: 当前对象名}
stdout: DISTORT_JSON=[{"src":名,"cur":名,"src_dims":[...],"cur_dims":[...]}, ...]
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
src_path, asset_path, map_path = argv[0], argv[1], argv[2]
with open(map_path, encoding="utf-8") as f:
    name_map = json.load(f)

TOL = 0.02  # 2% 尺寸容差


def dims_table(path):
    bpy.ops.wm.open_mainfile(filepath=path)
    out = {}
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data and len(o.data.vertices) > 0:
            out[o.name] = sorted((round(x, 4) for x in o.dimensions), reverse=True)
    return out


src = dims_table(src_path)
cur = dims_table(asset_path)

bad = []
for s, c in name_map.items():
    if s not in src or c not in cur:
        continue
    a, b = src[s], cur[c]
    if any(abs(x - y) > TOL * max(x, 1e-6) for x, y in zip(a, b)):
        bad.append({"src": s, "cur": c, "src_dims": a, "cur_dims": b})
print("DISTORT_JSON=" + json.dumps(bad, ensure_ascii=False))
