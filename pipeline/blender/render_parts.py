#!/usr/bin/env python3
"""部件级视图渲染：为每个几何部件生成孤立特写图（iso）与整体上下文定位图（ctx）。
ctx 中其余部件统一设为半透明材质（默认 alpha=0.3），目标部件保持原材质；
同时输出每个部件在 ctx 视图中的屏幕归一化包围盒，供后续绘制定位框。
用法: blender -b --factory-startup -noaudio --python render_parts.py -- \
    <in.blend> <out_dir> [--alpha 0.3] [--ctx 1.2] [--resolution 1024] \
    [--samples 32] [--engine cycles] [--only name1,name2]
输出: <out_dir>/iso/<part>.png, <out_dir>/ctx/<part>.png, <out_dir>/parts_meta.json
"""
import hashlib
import json
import math
import os
import re
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
in_path, out_dir = argv[0], argv[1]


def opt(name, default):
    return argv[argv.index(name) + 1] if name in argv else default


alpha = float(opt("--alpha", "0.3"))
ctx_scale = float(opt("--ctx", "1.2"))
resolution = int(opt("--resolution", "1024"))
samples = int(opt("--samples", "32"))
engine = opt("--engine", "cycles")
only = opt("--only", "")
only = set(only.split(",")) if only else None

iso_dir = os.path.join(out_dir, "iso")
ctx_dir = os.path.join(out_dir, "ctx")
os.makedirs(iso_dir, exist_ok=True)
os.makedirs(ctx_dir, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=in_path)
scene = bpy.context.scene

if engine == "cycles":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
        scene.cycles.denoiser = "OPTIX"
    except Exception as e:  # noqa: BLE001
        print("GPU setup fallback to CPU:", e)
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.resolution_x = scene.render.resolution_y = resolution
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
scene.render.film_transparent = True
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

mesh_objs = [
    o for o in bpy.data.objects
    if o.type == "MESH"
    and o.data
    and len(o.data.vertices) >= 3
    and len(o.data.polygons) >= 1
    and not o.hide_render
]
assert mesh_objs, "no visible geometric mesh objects"


def obj_pts(o):
    return [o.matrix_world @ Vector(c) for c in o.bound_box]


all_pts = [p for o in mesh_objs for p in obj_pts(o)]
mins_all = Vector((min(p.x for p in all_pts), min(p.y for p in all_pts), min(p.z for p in all_pts)))
maxs_all = Vector((max(p.x for p in all_pts), max(p.y for p in all_pts), max(p.z for p in all_pts)))
center_all = (mins_all + maxs_all) / 2
diag_all = (maxs_all - mins_all).length


def add_sun(name, rotation, energy):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = energy
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = rotation


add_sun("key", (math.radians(50), 0, math.radians(30)), 3.0)
add_sun("fill", (math.radians(60), 0, math.radians(-120)), 1.5)

cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.lens = 50


def look_at(obj, target):
    d = target - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


ghost = bpy.data.materials.new("PartGround_Ghost")
ghost.use_nodes = True
bsdf = ghost.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.55, 0.55, 0.6, 1)
bsdf.inputs["Alpha"].default_value = alpha
bsdf.inputs["Roughness"].default_value = 0.9
if hasattr(ghost, "surface_render_method"):
    ghost.surface_render_method = "DITHERED"

view_dir = Vector((1.0, -1.0, 0.6)).normalized()

meta_out_path = os.path.join(out_dir, "parts_meta.json")
parts_meta = {}
if only is not None and os.path.isfile(meta_out_path):
    with open(meta_out_path, encoding="utf-8") as f:
        parts_meta = json.load(f) or {}

used_stems = {}
for existing_part, existing_entry in parts_meta.items():
    if isinstance(existing_entry, dict) and isinstance(existing_entry.get("file"), str):
        st = os.path.splitext(os.path.basename(existing_entry["file"]))[0]
        if st:
            used_stems[st] = existing_part


def _safe_stem(part_name):
    stem = re.sub(r"[/\\\x00]+", "_", part_name).strip()
    if not stem or stem in (".", ".."):
        stem = "part"
    cand = stem
    if cand in used_stems and used_stems[cand] != part_name:
        digest = hashlib.sha1(part_name.encode("utf-8")).hexdigest()[:8]
        cand = f"{stem}_{digest}"
    used_stems[cand] = part_name
    return cand


targets = [o for o in mesh_objs if only is None or o.name in only]
for idx, tgt in enumerate(targets, 1):
    file_name = f"{_safe_stem(tgt.name)}.png"
    # 在 OBJECT 层级覆盖非目标网格的材质槽，避免污染共享 Mesh 数据块；
    # 对无材质槽的默认白模网格临时追加空槽以挂载半透明材质，并在渲染后完整还原。
    saved = {}
    temp_slot_meshes = []
    temp_slot_mesh_ids = set()
    for o in mesh_objs:
        if o is tgt:
            continue
        saved[o.name] = {
            "slots": [(s.link, s.material) for s in o.material_slots],
            "hide_render": o.hide_render,
        }
        if len(o.material_slots) == 0:
            ptr = o.data.as_pointer() if hasattr(o.data, "as_pointer") else id(o.data)
            if ptr not in temp_slot_mesh_ids:
                temp_slot_mesh_ids.add(ptr)
                temp_slot_meshes.append(o.data)
    for md in temp_slot_meshes:
        md.materials.append(None)
    for o in mesh_objs:
        if o is tgt:
            continue
        for s in o.material_slots:
            s.link = "OBJECT"
            s.material = ghost

    dist_all = diag_all * 1.4 + 0.3
    cam.location = center_all + view_dir * dist_all
    cam_data.lens = 50 / ctx_scale
    cam_data.clip_start = max(dist_all * 0.005, 0.001)
    cam_data.clip_end = dist_all * 50
    look_at(cam, center_all)
    scene.render.film_transparent = False
    scene.render.filepath = os.path.join(ctx_dir, file_name)
    bpy.ops.render.render(write_still=True)

    from bpy_extras.object_utils import world_to_camera_view
    cos = [world_to_camera_view(scene, cam, p) for p in obj_pts(tgt)]
    xs = [c.x for c in cos]
    ys = [c.y for c in cos]
    parts_meta[tgt.name] = {
        "ctx_bbox": [min(xs), min(ys), max(xs), max(ys)],
        "file": file_name,
    }

    tgt_was_hidden = tgt.hide_render
    tgt.hide_render = False
    for o in mesh_objs:
        if o is not tgt:
            o.hide_render = True
    tc = sum(obj_pts(tgt), Vector()) / 8
    tdiag = max((max(p[i] for p in obj_pts(tgt)) - min(p[i] for p in obj_pts(tgt))) for i in range(3))
    tdist = tdiag * 2.2 + max(tdiag * 0.1, 1e-4)
    cam_data.lens = 50
    cam_data.clip_start = max(tdist * 0.005, 1e-5)
    cam_data.clip_end = max(tdist * 50, 100)
    cam.location = tc + view_dir * tdist
    look_at(cam, tc)
    scene.render.film_transparent = True
    scene.render.filepath = os.path.join(iso_dir, file_name)
    bpy.ops.render.render(write_still=True)

    tgt.hide_render = tgt_was_hidden
    for o in mesh_objs:
        if o is tgt:
            continue
        o.hide_render = saved[o.name]["hide_render"]
        orig_slots = saved[o.name]["slots"]
        if orig_slots:
            for s, (lnk, mat) in zip(o.material_slots, orig_slots):
                s.material = mat
                s.link = lnk
        else:
            for s in o.material_slots:
                s.material = None
                s.link = "DATA"
    for md in temp_slot_meshes:
        md.materials.clear()
    print(f"PART {idx}/{len(targets)} {tgt.name}")

with open(meta_out_path, "w", encoding="utf-8") as f:
    json.dump(parts_meta, f, ensure_ascii=False, indent=1)
print("OK render_parts", out_dir, len(targets), "parts")
