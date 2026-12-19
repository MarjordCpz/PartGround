#!/usr/bin/env python3
"""朝向标准化：对顶层对象施加绕场景包围盒中心的刚体旋转（先 X 后 Y 再 Z），
写入顶层对象世界变换矩阵，保持局部网格顶点几何、对象名称、材质与层级不变。
用法: blender -b --factory-startup -noaudio --python apply_rotation.py -- \
    <in.blend> <rx_deg> <ry_deg> <rz_deg>
结果覆盖写回 <in.blend>（Blender 自动留存 .blend1 备份）。
"""
import math
import sys

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, rx, ry, rz = argv[0], float(argv[1]), float(argv[2]), float(argv[3])

bpy.ops.wm.open_mainfile(filepath=blend_path)

visible_objs = [
    o for o in bpy.data.objects
    if o.type == "MESH" and o.data and len(o.data.vertices) > 0 and not o.hide_render
]
mesh_objs = visible_objs or [
    o for o in bpy.data.objects
    if o.type == "MESH" and o.data and len(o.data.vertices) > 0
]
assert mesh_objs, "no mesh objects"

# 旋转中心 = 整体包围盒中心（保证模型原地转，不引入额外交移）
pts = []
for o in mesh_objs:
    for c in o.bound_box:
        pts.append(o.matrix_world @ Vector(c))
center = Vector(((min(p.x for p in pts) + max(p.x for p in pts)) / 2,
                 (min(p.y for p in pts) + max(p.y for p in pts)) / 2,
                 (min(p.z for p in pts) + max(p.z for p in pts)) / 2))

R = (Matrix.Translation(center)
     @ Matrix.Rotation(math.radians(rz), 4, "Z")
     @ Matrix.Rotation(math.radians(ry), 4, "Y")
     @ Matrix.Rotation(math.radians(rx), 4, "X")
     @ Matrix.Translation(-center))

tops = [o for o in bpy.data.objects if o.parent is None]
for o in tops:
    o.matrix_world = R @ o.matrix_world
bpy.context.view_layer.update()

# 刚体旋转保存在顶层对象的世界变换矩阵中，不执行 transform_apply，
# 从而避免旋转与非均匀缩放不可交换带来的网格剪切形变，保持局部顶点几何不变。

import os, time
t0 = time.time()
try:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
except RuntimeError as e:
    # 资产引用缺失外部文件时打包报错；只要文件实际写出就容忍
    if os.path.exists(blend_path) and os.path.getmtime(blend_path) >= t0 - 1:
        print("WARN save tolerated (pack errors):", str(e)[:200])
    else:
        raise
print(f"OK apply_rotation rx={rx} ry={ry} rz={rz} -> {blend_path}")
