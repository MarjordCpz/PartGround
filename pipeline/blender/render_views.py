#!/usr/bin/env python3
"""通用视角渲染（在 blender 内执行）。
用法:
  blender -b --factory-startup -noaudio --python render_views.py -- \
      <in.blend> <out_dir> --mode orbit|three [--azimuths 0,120,240] [--elevation 25] \
      [--resolution 768] [--samples 32] [--engine cycles]
- orbit: 绕 Z 轴按 azimuths 渲染一圈（elevation 固定），输出 orbit_<方位角>.png
- three: 标准三视图（front=+X 看向原点, side=+Y, top=+Z），输出 front/side/top.png
相机按整体包围盒自适配；透视相机；优先 Cycles GPU(OptiX)，失败回退 CPU。
"""
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
in_path, out_dir = argv[0], argv[1]


def opt(name, default):
    return argv[argv.index(name) + 1] if name in argv else default


mode = opt("--mode", "orbit")
azimuths = [float(x) for x in opt("--azimuths", "0,120,240").split(",")]
elevation = float(opt("--elevation", "25"))
resolution = int(opt("--resolution", "768"))
samples = int(opt("--samples", "32"))
engine = opt("--engine", "cycles")
dist_factor = float(opt("--dist-factor", "1.6"))  # 取景松紧：小=更贴近主体

os.makedirs(out_dir, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=in_path)
scene = bpy.context.scene

# ---------- 渲染设置 ----------
if engine == "cycles":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:  # 有 GPU 时走 OptiX；失败回退 CPU
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
        scene.cycles.denoiser = "OPTIX"
        print("GPU devices:", [d.name for d in prefs.devices if d.use])
    except Exception as e:  # noqa: BLE001
        print("GPU setup fallback to CPU:", e)
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.resolution_x = scene.render.resolution_y = resolution
# 限线程：大批量并发时避免单进程吃满 CPU 互相踩踏
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
scene.render.film_transparent = False
world = bpy.data.worlds.new("PartGround_World")
scene.world = world
world.use_nodes = True
if world.node_tree is not None:
    w_nodes = world.node_tree.nodes
    w_links = world.node_tree.links
    bg_node = w_nodes.get("Background") or w_nodes.new(type="ShaderNodeBackground")
    out_node = w_nodes.get("World Output") or w_nodes.new(type="ShaderNodeOutputWorld")
    for lnk in list(bg_node.inputs[0].links):
        w_links.remove(lnk)
    bg_node.inputs[0].default_value = (0.9, 0.9, 0.9, 1.0)
    bg_node.inputs[1].default_value = 1.0
    if not out_node.inputs[0].is_linked:
        w_links.new(bg_node.outputs[0], out_node.inputs[0])

# ---------- 场景包围盒 ----------
visible_objs = [
    o for o in bpy.data.objects
    if o.type == "MESH" and o.data and len(o.data.vertices) > 0 and not o.hide_render
]
mesh_objs = visible_objs or [
    o for o in bpy.data.objects
    if o.type == "MESH" and o.data and len(o.data.vertices) > 0
]
assert mesh_objs, "no mesh objects"
pts = []
for o in mesh_objs:
    for c in o.bound_box:
        pts.append(o.matrix_world @ Vector(c))
mins = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
maxs = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
center = (mins + maxs) / 2
diag = (maxs - mins).length
dist = diag * dist_factor + 0.5 * dist_factor

# ---------- 灯光（两个太阳光） ----------
def add_sun(name, rotation, energy):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = energy
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = rotation


add_sun("key", (math.radians(50), 0, math.radians(30)), 3.0)
add_sun("fill", (math.radians(60), 0, math.radians(-120)), 1.5)

# ---------- 相机 ----------
cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.lens = 50
cam_data.clip_start = max(dist * 0.005, 0.001)
cam_data.clip_end = max(dist * 50, 100)


def look_at(obj, target):
    d = target - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def render_one(cam_pos, out_name):
    cam.location = cam_pos
    look_at(cam, center)
    scene.render.filepath = os.path.join(out_dir, out_name)
    bpy.ops.render.render(write_still=True)
    print("WROTE", scene.render.filepath)


if mode == "orbit":
    for az in azimuths:
        a = math.radians(az)
        e = math.radians(elevation)
        pos = center + Vector((math.cos(a) * math.cos(e),
                               math.sin(a) * math.cos(e),
                               math.sin(e))) * dist
        render_one(pos, f"orbit_{int(az)}.png")
elif mode == "three":
    # 逐视图自动取景：按该视向的垂直截面尺寸适配，主体填 ~75% 画面（瘦长物体也饱满）
    import math as _m
    fov_half = cam_data.angle / 2  # Blender camera.angle 本身就是弧度

    def perp_extent(direction):
        d = direction.normalized()
        # 视平面内两个正交轴
        up_hint = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((0, 1, 0))
        ax1 = d.cross(up_hint).normalized()
        ax2 = d.cross(ax1).normalized()
        e1 = e2 = 0.0
        for p in pts:
            rel = p - center
            e1 = max(e1, abs(rel.dot(ax1)))
            e2 = max(e2, abs(rel.dot(ax2)))
        return max(e1, e2) * 2  # 全宽

    for vec, name in ((Vector((1, 0, 0)), "front.png"),
                      (Vector((0, 1, 0)), "side.png"),
                      (Vector((0, 0, 1)), "top.png")):
        ext = max(perp_extent(vec), 1e-3)
        d_view = ext / (2 * _m.tan(fov_half)) / 0.55 + ext * 0.05
        render_one(center + vec * d_view, name)
else:
    raise SystemExit(f"unknown mode {mode}")
print("OK render_views", mode, out_dir)
