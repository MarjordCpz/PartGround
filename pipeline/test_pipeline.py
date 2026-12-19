"""Offline unit tests for PartGround preprocessing and quality-control modules."""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image

import bake_nonmesh_task
import common as C
import detect_distortion
import detect_nonmesh_pool
import detect_scatter
import detect_shared_pool
import detect_unhidden
import fix_rig_widgets
import flip_task
import label_parts
import qc_taskset
import refresh_views
import replay_task
import s1a_filter
import s1b_orient
import s1c_name_parts
import s2_render
import select_taskset


class _FakeObjectRegistry(list):
    def get(self, name):
        return next((obj for obj in self if obj.name == name), None)

    def remove(self, obj, do_unlink=True):
        self.remove_calls.append((obj.name, do_unlink))
        super().remove(obj)

    def __init__(self, items):
        super().__init__(items)
        self.remove_calls = []


class PipelineUnitTests(unittest.TestCase):
    def test_parse_bool_strict(self):
        for mod in (C, s1a_filter, qc_taskset):
            self.assertIs(mod._parse_bool(True, "ok"), True)
            self.assertIs(mod._parse_bool(False, "ok"), False)
            for bad in ("false", "true", None, 0, 1, [], {}):
                with self.assertRaises(ValueError):
                    mod._parse_bool(bad, "ok")

    def test_s1a_and_qc_reject_string_booleans_and_track_view_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            td = root / "data" / "tasks" / "t1"
            (td / "work" / "filter").mkdir(parents=True)
            for az in (0, 120, 240):
                (td / "work" / "filter" / f"orbit_{az}.png").write_bytes(b"png")

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")):
                # Missing views returns ok=None so subsequent runs retry once views are rendered
                missing_qc = qc_taskset.do_one({"id": "t1"})
                self.assertIsNone(missing_qc["ok"])
                self.assertEqual(missing_qc["issues"], ["missing_views"])
                self.assertFalse(qc_taskset._is_qc_fresh("t1", {"t1": missing_qc}))

            (td / "views").mkdir(parents=True)
            for v in ("front", "side", "top"):
                Image.new("RGB", (8, 8), (200, 200, 200)).save(td / "views" / f"{v}.png")

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "source_blend", return_value="src.blend"), \
                 patch.object(C, "vlm_ask", return_value='{"single": "false", "reason": "set"}'):
                with self.assertRaises(ValueError):
                    s1a_filter.do_one("t1", {"name": "Table Set"})
                self.assertFalse((td / "meta.json").exists())

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "vlm_ask", return_value='{"ok": "false", "issues": ["blank_front"]}'):
                verdict = qc_taskset.do_one({"id": "t1"})
                self.assertIsNone(verdict["ok"])
                self.assertIn("vlm_err", verdict["issues"])

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "vlm_ask", return_value='{"ok": true, "issues": [], "note": "good"}'):
                good_qc = qc_taskset.do_one({"id": "t1"})
                self.assertIs(good_qc["ok"], True)
                self.assertIn("view_hashes", good_qc)
                self.assertTrue(qc_taskset._is_qc_fresh("t1", {"t1": good_qc}))
                # Modifying front.png invalidates cached QC freshness
                Image.new("RGB", (8, 8), (50, 100, 150)).save(td / "views" / "front.png")
                self.assertFalse(qc_taskset._is_qc_fresh("t1", {"t1": good_qc}))

    def test_select_taskset_group_of_no_substring_shadowing(self):
        expected = {
            "carpet": "家居用品",
            "tablet": "电子电器",
            "table-lamps": "灯具照明",
            "tool": "工具器械",
            "house": "建筑构件",
            "military": "武器军事",
            "landscape-nature": "户外景观",
            "nature-indoor": "户外景观",
            "outdoor-furniture": "户外景观",
            "outdoor-light": "灯具照明",
            "kitchen": "家居用品",
            "stool": "家具",
            "ai": "其他",
        }
        for cat, group in expected.items():
            self.assertEqual(select_taskset.group_of(cat), group, msg=f"cat={cat!r}")

    def test_detect_scatter_clean_returns_empty_dict_and_clears_old_record(self):
        parts2 = [
            {"name": "body", "center": [0.0, 0.0, 0.0], "dims": [1.0, 1.0, 1.0]},
            {"name": "far_piece", "center": [20.0, 0.0, 0.0], "dims": [0.2, 0.2, 0.2]},
        ]
        self.assertIsNone(detect_scatter.analyze(parts2[:1]))
        res2 = detect_scatter.analyze(parts2)
        self.assertIsNotNone(res2)
        self.assertEqual(res2["out_names"], ["far_piece"])
        touching2 = [
            {"name": "body", "center": [0.0, 0.0, 0.0], "dims": [1.0, 1.0, 1.0]},
            {"name": "lid", "center": [0.0, 0.0, 0.6], "dims": [1.0, 1.0, 0.2]},
        ]
        self.assertIsNone(detect_scatter.analyze(touching2))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            td = root / "data" / "tasks" / "clean_obj"
            td.mkdir(parents=True)
            (td / "asset.blend").write_text("b", encoding="utf-8")
            (root / "data" / "excluded" / "single_mesh" / "excl_obj").mkdir(parents=True)
            scatter_dst = root / "data" / "audit" / "scatter.json"
            C.save_json({"clean_obj": {"n_out": 1}, "excl_obj": {"n_out": 2}}, str(scatter_dst))

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", return_value=(True, "CENTERS_JSON=" + json.dumps(touching2))):
                v_clean = detect_scatter.do_one("clean_obj")
                v_excl = detect_scatter.do_one("excl_obj")
                self.assertEqual(v_clean, {})
                self.assertEqual(v_excl, {})
                _, merged, n_err = detect_scatter._merge_audit_dict(
                    [("clean_obj", "ok", v_clean), ("excl_obj", "ok", v_excl)],
                    str(scatter_dst),
                )
            self.assertEqual(n_err, 0)
            self.assertEqual(merged, {})

    def test_fix_rig_widgets_prenaming_and_postnaming_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Pre-naming (<2 remaining parts after widget removal) -> excluded/rig_only
            pre_excl = root / "data" / "tasks" / "pre_rig_only"
            pre_excl.mkdir(parents=True)
            (pre_excl / "asset.blend").write_text("blend", encoding="utf-8")
            (pre_excl / "meta.json").write_text(json.dumps({
                "id": "pre_rig_only",
                "orientation": {"done": True},
            }), encoding="utf-8")

            def fake_pre_excl(script, args, **kwargs):
                if script == "dump_parts.py":
                    return True, "PARTS_JSON=" + json.dumps([
                        {"name": "Body"},
                        {"name": "WGT-root"},
                    ])
                if script == "detect_rig_widgets.py":
                    return True, 'WIDGETS_JSON=["WGT-root"]'
                return True, ""

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_pre_excl):
                self.assertEqual(fix_rig_widgets.do_one("pre_rig_only"), "excluded(1)")
            self.assertTrue((root / "data" / "excluded" / "rig_only" / "pre_rig_only" / "meta.json").is_file())

            # Pre-naming (>=2 remaining parts + widget) -> removes widget from blend & sets rig_precleaned
            pre_keep = root / "data" / "tasks" / "pre_rig_keep"
            pre_keep.mkdir(parents=True)
            (pre_keep / "asset.blend").write_text("blend", encoding="utf-8")
            (pre_keep / "meta.json").write_text(json.dumps({
                "id": "pre_rig_keep",
                "orientation": {"done": True},
            }), encoding="utf-8")
            pre_calls = []

            def fake_pre_keep(script, args, **kwargs):
                pre_calls.append(script)
                if script == "dump_parts.py":
                    return True, "PARTS_JSON=" + json.dumps([
                        {"name": "Body"},
                        {"name": "Wheel"},
                        {"name": "WGT-ctrl"},
                    ])
                if script == "detect_rig_widgets.py":
                    return True, 'WIDGETS_JSON=["WGT-ctrl"]'
                if script == "remove_objects.py":
                    return True, 'REMOVED_JSON=["WGT-ctrl"]'
                return True, ""

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_pre_keep):
                self.assertEqual(fix_rig_widgets.do_one("pre_rig_keep"), "removed 1/3")
                self.assertEqual(fix_rig_widgets.do_one("pre_rig_keep"), "skip:done")
            self.assertEqual(pre_calls, ["dump_parts.py", "detect_rig_widgets.py", "remove_objects.py"])
            self.assertTrue(C.load_json(str(pre_keep / "meta.json"))["rig_precleaned"])

            # Post-naming single-mesh and context-ghost cleanup
            td1 = root / "data" / "tasks" / "single1"
            td1.mkdir(parents=True)
            (td1 / "asset.blend").write_text("blend", encoding="utf-8")
            (td1 / "meta.json").write_text(json.dumps({
                "id": "single1",
                "parts": [{"name": "body", "source_name": "Mesh"}],
                "n_parts": 1,
            }), encoding="utf-8")
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", return_value=(True, "WIDGETS_JSON=[]")):
                self.assertEqual(fix_rig_widgets.do_one("single1"), "excluded(1)")
            self.assertTrue((root / "data" / "excluded" / "single_mesh" / "single1" / "meta.json").is_file())

            td2 = root / "data" / "tasks" / "rigged2"
            for sub in ("views", "parts", "parts_labeled", "work/parts/iso", "work/parts/ctx"):
                (td2 / sub).mkdir(parents=True)
            (td2 / "asset.blend").write_text("blend", encoding="utf-8")
            (td2 / "views" / "front.png").write_bytes(b"png")
            for nm in ("body", "wheel", "ctrl_ring"):
                (td2 / "parts" / f"{nm}.png").write_bytes(b"png")
                (td2 / "parts_labeled" / f"{nm}.png").write_bytes(b"png")
                (td2 / "work" / "parts" / "iso" / f"{nm}.png").write_bytes(b"png")
                (td2 / "work" / "parts" / "ctx" / f"{nm}.png").write_bytes(b"png")
            (td2 / "meta.json").write_text(json.dumps({
                "id": "rigged2",
                "parts": [
                    {"name": "body", "source_name": "Body"},
                    {"name": "wheel", "source_name": "Wheel"},
                    {"name": "ctrl_ring", "source_name": "WGT-ring"},
                ],
                "n_parts": 3,
                "stage2": {"views": 3, "part_images": 3},
            }), encoding="utf-8")

            def fake_post(script, args, **kwargs):
                if script == "detect_rig_widgets.py":
                    return True, 'WIDGETS_JSON=["ctrl_ring"]'
                if script == "remove_objects.py":
                    return True, 'REMOVED_JSON=["ctrl_ring"]'
                return True, ""

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_post):
                self.assertEqual(fix_rig_widgets.do_one("rigged2"), "removed 1/3")
            self.assertFalse((td2 / "views").exists())
            self.assertFalse((td2 / "work" / "parts" / "ctx").exists())
            self.assertFalse((td2 / "parts").exists())
            self.assertFalse((td2 / "parts_labeled").exists())
            self.assertFalse((td2 / "work" / "parts" / "iso" / "ctrl_ring.png").exists())
            self.assertTrue((td2 / "work" / "parts" / "iso" / "body.png").is_file())

    def test_s1c_work_parts_sync_eliminates_swap_collision_and_validates_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_blend = root / "source.blend"
            src_blend.write_text("pristine-source", encoding="utf-8")
            td = root / "data" / "tasks" / "chair1"
            wd = td / "work" / "parts"
            (wd / "iso").mkdir(parents=True)
            (wd / "ctx").mkdir(parents=True)
            (td / "asset.blend").write_text("blend", encoding="utf-8")

            # Source object "Group/leg" (with slash!) is RED; source object "seat" is BLUE.
            # Verified names map "Group/leg" -> "seat" and "seat" -> "backrest"!
            # Without syncing work/parts/, s2_render for "seat" would falsely pick up the BLUE image!
            Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(wd / "iso" / "Group_leg.png")
            Image.new("RGB", (32, 32), (255, 0, 0)).save(wd / "ctx" / "Group_leg.png")
            Image.new("RGBA", (32, 32), (0, 0, 255, 255)).save(wd / "iso" / "seat.png")
            Image.new("RGB", (32, 32), (0, 0, 255)).save(wd / "ctx" / "seat.png")
            (wd / "parts_meta.json").write_text(json.dumps({
                "Group/leg": {"ctx_bbox": [0.1, 0.1, 0.4, 0.4], "file": "Group_leg.png"},
                "seat": {"ctx_bbox": [0.5, 0.5, 0.9, 0.9], "file": "seat.png"},
            }), encoding="utf-8")
            (td / "meta.json").write_text(json.dumps({
                "name": "Chair",
                "source_blend": str(src_blend),
                "orientation": {"upright": True, "fix_x": 0, "fix_y": 0, "front_view": 1, "rz": 0, "done": True},
            }), encoding="utf-8")

            objects = _FakeObjectRegistry([
                SimpleNamespace(name="Group/leg", type="MESH", hide_render=False),
                SimpleNamespace(name="seat", type="MESH", hide_render=False),
                SimpleNamespace(name="backrest", type="EMPTY", hide_render=False),
            ])
            fake_bpy = SimpleNamespace(
                data=SimpleNamespace(objects=objects),
                ops=SimpleNamespace(wm=SimpleNamespace(
                    open_mainfile=lambda **kw: None,
                    save_as_mainfile=lambda **kw: None,
                )),
            )
            dumped = [
                {"name": "Group/leg", "dims": [0.1, 0.1, 0.5], "materials": []},
                {"name": "seat", "dims": [0.5, 0.5, 0.1], "materials": []},
            ]
            rename_script = Path(__file__).resolve().parent / "blender" / "rename_apply.py"

            def fake_blender(script, args, **kwargs):
                if script == "dump_parts.py":
                    return True, "PARTS_JSON=" + json.dumps(dumped)
                if script == "rename_apply.py":
                    buf = io.StringIO()
                    with patch.dict(sys.modules, {"bpy": fake_bpy}), \
                         patch.object(sys, "argv", ["rename_apply.py", "--", *[str(a) for a in args]]), \
                         contextlib.redirect_stdout(buf):
                        runpy.run_path(str(rename_script), run_name="__main__")
                    return True, buf.getvalue()
                if script == "render_views.py":
                    vdir = Path(args[1])
                    vdir.mkdir(parents=True, exist_ok=True)
                    for v in ("front", "side", "top"):
                        Image.new("RGB", (32, 32), (240, 240, 240)).save(vdir / f"{v}.png")
                    return True, ""
                return True, ""

            # Empty/missing ctx render must fail semantic_names instead of calling VLM with 1 image
            (wd / "ctx" / "seat.png").write_bytes(b"")
            with patch.object(C, "vlm_ask", return_value="draft_name"):
                with self.assertRaises(RuntimeError):
                    s1c_name_parts.semantic_names({"name": "Chair"}, dumped, str(wd), 1)
            Image.new("RGB", (32, 32), (0, 0, 255)).save(wd / "ctx" / "seat.png")

            # Default mode without verified_names.json exports candidate_names.json and pauses
            vlm_replies = iter(["draft_leg", "draft_seat"])
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender), \
                 patch.object(C, "vlm_ask", side_effect=lambda *a, **k: next(vlm_replies)):
                self.assertEqual(s1c_name_parts.do_one("chair1", vlm_workers=1), "pending_verification")
            self.assertTrue(C.load_json(str(td / "meta.json"))["candidate_names_ready"])

            # Now write verified_names.json mapping "Group/leg" -> "seat" and "seat" -> "backrest"
            (td / "verified_names.json").write_text(json.dumps({
                "Group/leg": "seat",
                "seat": "backrest",
            }), encoding="utf-8")
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender):
                self.assertEqual(s1c_name_parts.do_one("chair1", vlm_workers=1), "named 2/2")
                self.assertEqual(s2_render.do_one("chair1"), "views=3 parts=2")

            # Verify parts/seat.png came from Group/leg (RED at top-left), NOT old seat (BLUE)!
            seat_img = Image.open(td / "parts" / "seat.png")
            backrest_img = Image.open(td / "parts" / "backrest.png")
            self.assertEqual(seat_img.getpixel((2, 2)), (255, 0, 0))
            self.assertEqual(backrest_img.getpixel((2, 2)), (0, 0, 255))

            # Second --apply-verified swapping "seat" <-> "backrest" preserves renames.json source_name keys
            # and swaps work/parts/{iso,ctx} in lockstep!
            (td / "verified_names.json").write_text(json.dumps({
                "Group/leg": "backrest",
                "seat": "seat",
            }), encoding="utf-8")
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender):
                self.assertEqual(s1c_name_parts.do_one("chair1", vlm_workers=1, apply_verified=True), "verified 2/2")
                self.assertEqual(s2_render.do_one("chair1"), "views=3 parts=2")

            self.assertEqual(
                C.load_json(str(wd / "renames.json")),
                {"Group/leg": "backrest", "seat": "seat"},
            )
            self.assertEqual(Image.open(td / "parts" / "backrest.png").getpixel((2, 2)), (255, 0, 0))
            self.assertEqual(Image.open(td / "parts" / "seat.png").getpixel((2, 2)), (0, 0, 255))

    def test_s1c_excludes_under_two_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            td = root / "data" / "tasks" / "one_part"
            td.mkdir(parents=True)
            (td / "asset.blend").write_text("b", encoding="utf-8")
            (td / "meta.json").write_text(json.dumps({
                "orientation": {"done": True},
            }), encoding="utf-8")
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", return_value=(True, 'PARTS_JSON=[{"name":"only","dims":[1,1,1],"materials":[]}]')):
                res = s1c_name_parts.do_one("one_part", 1)
            self.assertEqual(res, "skip:excluded(1)")
            self.assertTrue((root / "data" / "excluded" / "single_mesh" / "one_part" / "meta.json").is_file())

    def test_bake_nonmesh_rejects_blender_errors_without_marking_baked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            td = root / "data" / "tasks" / "cable1"
            td.mkdir(parents=True)
            (td / "asset.blend").write_text("blend", encoding="utf-8")
            (td / "meta.json").write_text(json.dumps({
                "name": "Lamp",
                "parts": [{"name": "base", "source_name": "Cylinder"}],
                "n_parts": 1,
            }), encoding="utf-8")
            for bad_ret in ((False, "BAKED_JSON=[]"), (True, "crash without marker")):
                with patch.object(C, "ROOT", str(root)), \
                     patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                     patch.object(C, "run_blender", return_value=bad_ret):
                    with self.assertRaises(RuntimeError):
                        bake_nonmesh_task.do_one("cable1", 1)
                self.assertNotIn("nonmesh_baked", C.load_json(str(td / "meta.json")))

    def test_flip_task_accumulates_history_and_rebuilds_parts_labeled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            td = root / "data" / "tasks" / "box1"
            (td / "work" / "parts" / "iso").mkdir(parents=True)
            (td / "work" / "parts" / "ctx").mkdir(parents=True)
            (td / "asset.blend").write_text("blend", encoding="utf-8")
            (td / "meta.json").write_text(json.dumps({
                "name": "Box",
                "parts": [
                    {"name": "lid", "source_name": "Mesh.001", "dims": [1, 1, 0.2]},
                    {"name": "body", "source_name": "Mesh.002", "dims": [1, 1, 1]},
                ],
            }), encoding="utf-8")
            with patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")):
                with self.assertRaises(FileNotFoundError):
                    s2_render.compose_part_images("box1", C.load_json(str(td / "meta.json")))

            def fake_blender(script, args, **kwargs):
                if script == "apply_rotation.py":
                    return True, ""
                if script == "dump_centers.py":
                    return True, "CENTERS_JSON=" + json.dumps([
                        {"name": "lid", "center": [0.0, 0.0, 0.6], "dims": [1.0, 1.0, 0.2]},
                        {"name": "body", "center": [0.0, 0.0, 0.0], "dims": [1.0, 1.0, 1.0]},
                    ])
                if script == "render_parts.py":
                    out_wd = Path(args[1])
                    (out_wd / "iso").mkdir(parents=True, exist_ok=True)
                    (out_wd / "ctx").mkdir(parents=True, exist_ok=True)
                    for nm in ("lid", "body"):
                        Image.new("RGBA", (32, 32), (200, 50, 50, 255)).save(out_wd / "iso" / f"{nm}.png")
                        Image.new("RGB", (32, 32), (220, 220, 220)).save(out_wd / "ctx" / f"{nm}.png")
                    (out_wd / "parts_meta.json").write_text(json.dumps({
                        "lid": {"ctx_bbox": [0.2, 0.5, 0.8, 0.9], "file": "lid.png"},
                        "body": {"ctx_bbox": [0.2, 0.1, 0.8, 0.6], "file": "body.png"},
                    }), encoding="utf-8")
                    return True, ""
                if script == "render_views.py":
                    vdir = Path(args[1])
                    vdir.mkdir(parents=True, exist_ok=True)
                    for v in ("front", "side", "top"):
                        Image.new("RGB", (32, 32), (240, 240, 240)).save(vdir / f"{v}.png")
                    return True, ""
                return True, ""

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender):
                flip_task.flip_one("box1", rx=180.0, ry=0.0, rz=0.0)
                flip_task.flip_one("box1", rx=0.0, ry=0.0, rz=90.0)
                self.assertEqual(s2_render.do_one("box1"), "skip:done")

            updated = C.load_json(str(td / "meta.json"))
            self.assertEqual(
                updated["orientation"]["flip_corrections"],
                [{"rx": 180.0, "ry": 0.0, "rz": 0.0}, {"rx": 0.0, "ry": 0.0, "rz": 90.0}],
            )
            self.assertTrue((td / "parts_labeled" / "lid.png").is_file())
            self.assertTrue((td / "parts_labeled" / "body.png").is_file())

    def test_s1b_resets_orientation_when_blend_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.blend"
            src.write_text("pristine", encoding="utf-8")
            td = root / "data" / "tasks" / "obj1"
            (td / "work" / "orient1").mkdir(parents=True)
            (td / "work" / "orient2").mkdir(parents=True)
            for az in range(0, 360, 45):
                (td / "work" / "orient1" / f"orbit_{az}.png").write_bytes(b"png")
                (td / "work" / "orient2" / f"orbit_{az}.png").write_bytes(b"png")
            # Partial orientation saved earlier, but asset.blend was removed -> must NOT skip stage 1!
            (td / "meta.json").write_text(json.dumps({
                "name": "Lamp",
                "source_blend": str(src),
                "filter": {"single": True},
                "orientation": {"upright": False, "fix_x": 90.0, "fix_y": 0.0, "done": False},
            }), encoding="utf-8")
            rot_calls = []

            def fake_blender(script, args, **kwargs):
                if script == "apply_rotation.py":
                    rot_calls.append((float(args[1]), float(args[2]), float(args[3])))
                if script == "render_views.py":
                    od = Path(args[1])
                    od.mkdir(parents=True, exist_ok=True)
                    for az in range(0, 360, 45):
                        (od / f"orbit_{az}.png").write_bytes(b"png")
                return True, ""

            vlm_answers = iter([
                '{"upright": false, "fix_x": 90, "fix_y": 0}',
                '{"front_view": 3}',
            ])
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender), \
                 patch.object(C, "vlm_ask", side_effect=lambda *a, **k: next(vlm_answers)):
                ori = s1b_orient.do_one("obj1")
            self.assertTrue(ori["done"])
            self.assertEqual(rot_calls, [(90.0, 0.0, 0.0), (0.0, 0.0, 270.0)])

    def test_excluded_tasks_skipped_across_stages_and_bare_filename_save_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "excluded" / "single_mesh" / "ex1").mkdir(parents=True)
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")):
                self.assertTrue(C.is_excluded("ex1"))
                self.assertFalse(C.is_excluded("clean1"))
                self.assertEqual(s1a_filter.do_one("ex1", {}), "skip:excluded")
                self.assertEqual(s1b_orient.do_one("ex1"), "skip:excluded")
                self.assertEqual(s1c_name_parts.do_one("ex1"), "skip:excluded")
                self.assertEqual(fix_rig_widgets.do_one("ex1"), "skip:excluded")
                self.assertEqual(s2_render.do_one("ex1"), "skip:excluded")
                self.assertEqual(label_parts.build_one("ex1", 64), "skip:excluded")
                self.assertEqual(qc_taskset.do_one({"id": "ex1"}), "skip:excluded")
                self.assertEqual(refresh_views.do_one("ex1"), "skip:excluded")

            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                C.save_json({"ok": True}, "bare_out.json")
                self.assertEqual(C.load_json("bare_out.json"), {"ok": True})
                qc_taskset._merge_save_qc({"t1": {"ok": True, "issues": [], "note": ""}}, "bare_qc.json")
                self.assertTrue(C.load_json("bare_qc.json")["t1"]["ok"])
            finally:
                os.chdir(old_cwd)

    def test_multiword_verified_names_normalized_without_truncation(self):
        self.assertEqual(s1c_name_parts._normalize_verified_name("rear left leg"), "rear_left_leg")
        self.assertEqual(s1c_name_parts._normalize_verified_name("Seat Cushion"), "seat_cushion")
        self.assertEqual(s1c_name_parts._normalize_verified_name("front-right   wheel"), "front_right_wheel")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "verified_names.json").write_text(json.dumps({
                "Cube.001": "rear left leg",
                "Cube.002": "seat cushion",
            }), encoding="utf-8")
            loaded = s1c_name_parts._load_verified_names(str(td))
            self.assertEqual(loaded, {"Cube.001": "rear_left_leg", "Cube.002": "seat_cushion"})

    def test_bake_nonmesh_preserves_renames_json_and_replay_strips_baked_nonmesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.blend"
            src.write_text("src", encoding="utf-8")
            td = root / "data" / "tasks" / "lamp1"
            wd = td / "work" / "parts"
            (wd / "iso").mkdir(parents=True)
            (wd / "ctx").mkdir(parents=True)
            (td / "views").mkdir(parents=True)
            (td / "asset.blend").write_text("blend", encoding="utf-8")
            (wd / "renames.json").write_text(json.dumps({"Cyl.001": "lamp_base"}), encoding="utf-8")
            (wd / "candidate_names.json").write_text(json.dumps({"Cyl.001": "lamp_base"}), encoding="utf-8")
            (td / "meta.json").write_text(json.dumps({
                "name": "Lamp",
                "source_blend": str(src),
                "orientation": {
                    "done": True,
                    "fix_x": 90,
                    "fix_y": 0,
                    "rz": 0,
                    "flip_corrections": [{"rx": 180, "ry": 0, "rz": 0}, {"rx": 0, "ry": 0, "rz": 90}],
                },
                "parts": [{"name": "lamp_base", "source_name": "Cyl.001"}],
                "n_parts": 1,
                "names_verified": True,
            }), encoding="utf-8")

            objects = _FakeObjectRegistry([
                SimpleNamespace(name="lamp_base", type="MESH", hide_render=False),
                SimpleNamespace(name="Curve.001", type="MESH", hide_render=False),
            ])
            fake_bpy = SimpleNamespace(
                data=SimpleNamespace(objects=objects),
                ops=SimpleNamespace(wm=SimpleNamespace(
                    open_mainfile=lambda **kw: None,
                    save_as_mainfile=lambda **kw: None,
                )),
            )
            rename_script = Path(__file__).resolve().parent / "blender" / "rename_apply.py"
            bake_calls = [0]
            rot_calls = []
            replay_stage_order = []

            def fake_blender(script, args, **kwargs):
                if script == "bake_nonmesh.py":
                    bake_calls[0] += 1
                    return True, ('BAKED_JSON=["Curve.001"]' if bake_calls[0] == 1 else "BAKED_JSON=[]")
                if script == "detect_rig_widgets.py":
                    replay_stage_order.append("detect_rig_widgets.py")
                    return True, 'WIDGETS_JSON=["WGT-helper"]'
                if script == "remove_objects.py":
                    replay_stage_order.append("remove_objects.py")
                    return True, 'REMOVED_JSON=["WGT-helper"]'
                if script == "render_parts.py":
                    replay_stage_order.append("render_parts.py")
                    (wd / "iso").mkdir(parents=True, exist_ok=True)
                    (wd / "ctx").mkdir(parents=True, exist_ok=True)
                    for nm in ("Curve.001", "Cyl.001"):
                        Image.new("RGBA", (16, 16), (200, 50, 50, 255)).save(wd / "iso" / f"{nm}.png")
                        Image.new("RGB", (16, 16), (220, 220, 220)).save(wd / "ctx" / f"{nm}.png")
                    return True, ""
                if script == "apply_rotation.py":
                    rot_calls.append(tuple(float(x) for x in args[1:4]))
                    # Pristine source_blend has Curve.001 as CURVE, not MESH!
                    objects[:] = [
                        SimpleNamespace(name="Cyl.001", type="MESH", hide_render=False),
                        SimpleNamespace(name="Curve.001", type="CURVE", hide_render=False),
                    ]
                    return True, ""
                if script == "rename_apply.py":
                    buf = io.StringIO()
                    with patch.dict(sys.modules, {"bpy": fake_bpy}), \
                         patch.object(sys, "argv", ["rename_apply.py", "--", *[str(a) for a in args]]), \
                         contextlib.redirect_stdout(buf):
                        runpy.run_path(str(rename_script), run_name="__main__")
                    return True, buf.getvalue()
                if script == "dump_parts.py":
                    return True, "PARTS_JSON=" + json.dumps([
                        {"name": o.name, "dims": [0.2, 0.2, 0.5], "materials": ["mat"]}
                        for o in objects if o.type == "MESH"
                    ])
                return True, ""

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender), \
                 patch.object(C, "vlm_ask", return_value="power_cord"):
                r1 = bake_nonmesh_task.do_one("lamp1", vlm_workers=1)
            self.assertEqual(r1, "pending_verification")

            # While pending_baked_parts is present, s1c_name_parts must refuse to bypass it!
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")):
                with self.assertRaises(RuntimeError):
                    s1c_name_parts.do_one("lamp1", vlm_workers=1)

            (td / "verified_names.json").write_text(json.dumps({
                "Cyl.001": "lamp base",
                "Curve.001": "braided power cord",
            }), encoding="utf-8")
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender):
                r2 = bake_nonmesh_task.do_one("lamp1", vlm_workers=1, apply_verified=True)
            self.assertEqual(r2, "baked 1 named 1")
            self.assertEqual(
                C.load_json(str(wd / "renames.json")),
                {"Cyl.001": "lamp_base", "Curve.001": "braided_power_cord"},
            )
            m2 = C.load_json(str(td / "meta.json"))
            self.assertTrue(m2["names_verified"])
            self.assertTrue(m2["nonmesh_baked"])

            replay_stage_order.clear()
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", side_effect=fake_blender):
                self.assertEqual(replay_task.do_one("lamp1"), "replayed")
            self.assertEqual(
                replay_stage_order,
                ["detect_rig_widgets.py", "remove_objects.py", "render_parts.py"],
            )
            self.assertEqual(
                rot_calls,
                [(90.0, 0.0, 0.0), (180.0, 0.0, 0.0), (0.0, 0.0, 90.0)],
            )
            m_rep = C.load_json(str(td / "meta.json"))
            self.assertEqual([p["name"] for p in m_rep["parts"]], ["lamp_base"])
            self.assertNotIn("nonmesh_baked", m_rep)
            self.assertEqual(C.load_json(str(wd / "renames.json")), {"Cyl.001": "lamp_base"})

    def test_audit_scripts_clear_resolved_entries_and_guard_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            td = root / "data" / "tasks" / "a1"
            td.mkdir(parents=True)
            (td / "asset.blend").write_text("b", encoding="utf-8")
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(C, "run_blender", return_value=(False, 'NONMESH_JSON=[{"name":"c"}]')):
                self.assertIsNone(detect_nonmesh_pool.do_one("a1"))
                self.assertIsNone(detect_shared_pool.do_one("a1"))

            dict_dst = str(root / "audit_dict.json")
            C.save_json({"old_fixed": ["x"], "keep_other": ["y"], "err_keep": ["z"]}, dict_dst)
            for mod in (detect_nonmesh_pool, detect_unhidden, detect_distortion, detect_scatter):
                mod._merge_audit_dict(
                    [("old_fixed", "ok", []), ("new_hit", "ok", ["hit"]), ("err_keep", "ok", None)],
                    dict_dst,
                )
                merged = C.load_json(dict_dst)
                self.assertNotIn("old_fixed", merged)
                self.assertEqual(merged["keep_other"], ["y"])
                self.assertEqual(merged["err_keep"], ["z"])
                self.assertEqual(merged["new_hit"], ["hit"])
                C.save_json({"old_fixed": ["x"], "keep_other": ["y"], "err_keep": ["z"]}, dict_dst)

            list_dst = str(root / "audit_list.json")
            C.save_json(["old_fixed", "keep_other", "err_keep"], list_dst)
            detect_shared_pool._merge_audit_list(
                [("old_fixed", "ok", False), ("new_hit", "ok", True), ("err_keep", "ok", None)],
                list_dst,
            )
            self.assertEqual(C.load_json(list_dst), ["err_keep", "keep_other", "new_hit"])

    def test_dump_parts_and_centers_compute_world_aabb_after_rotation(self):
        # Local vertices span X in [0, 2], Y in [0, 0.4], Z in [0, 1].
        # 90 deg rotation around Z maps (x, y, z) -> (-y, x, z), so world AABB spans:
        # X in [-0.4, 0.0] (dim 0.4, center -0.2), Y in [0.0, 2.0] (dim 2.0, center 1.0), Z in [0.0, 1.0] (dim 1.0, center 0.5).
        class _Rot90Z:
            def __matmul__(self, co):
                return (-co[1], co[0], co[2])

        verts = [
            SimpleNamespace(co=(0.0, 0.0, 0.0)),
            SimpleNamespace(co=(2.0, 0.0, 0.0)),
            SimpleNamespace(co=(2.0, 0.4, 1.0)),
            SimpleNamespace(co=(0.0, 0.4, 1.0)),
        ]
        mesh_obj = SimpleNamespace(
            name="beam",
            type="MESH",
            hide_render=False,
            matrix_world=_Rot90Z(),
            dimensions=(2.0, 0.4, 1.0),  # stale local dimensions that must NOT be used
            material_slots=[SimpleNamespace(material=SimpleNamespace(name="steel"))],
            data=SimpleNamespace(vertices=verts, polygons=[0]),
        )
        null_mesh = SimpleNamespace(name="WGT-null", type="MESH", hide_render=False, data=None)
        fake_bpy = SimpleNamespace(
            data=SimpleNamespace(objects=[mesh_obj, null_mesh]),
            ops=SimpleNamespace(wm=SimpleNamespace(open_mainfile=lambda **kw: None)),
        )
        blender_dir = Path(__file__).resolve().parent / "blender"

        for script_name, prefix in (("dump_parts.py", "PARTS_JSON="), ("dump_centers.py", "CENTERS_JSON=")):
            buf = io.StringIO()
            with patch.dict(sys.modules, {"bpy": fake_bpy}), \
                 patch.object(sys, "argv", [script_name, "--", "dummy.blend"]), \
                 contextlib.redirect_stdout(buf):
                runpy.run_path(str(blender_dir / script_name), run_name="__main__")
            line = next(ln for ln in buf.getvalue().splitlines() if ln.startswith(prefix))
            parsed = json.loads(line[len(prefix):])
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["dims"], [0.4, 2.0, 1.0])
            self.assertEqual(parsed[0]["center"], [-0.2, 1.0, 0.5])

    def test_stage_cli_exit_codes_and_stage1_stage2_validators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids_file = root / "ids.txt"
            ids_file.write_text("task1\n", encoding="utf-8")

            # CLI main() exits with code 1 when n_err > 0
            with patch.object(sys, "argv", ["s2_render.py", "--ids", str(ids_file)]), \
                 patch.object(C, "run_pool", return_value=[("task1", "err", "RuntimeError('boom')")]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    s2_render.main()
                self.assertEqual(ctx.exception.code, 1)

            # qc_taskset.main(): ok=False (low-quality view flagged) does NOT exit 1; ok=None (error) DOES exit 1
            td = root / "data" / "tasks" / "task1"
            (td / "views").mkdir(parents=True)
            for v in ("front", "side", "top"):
                Image.new("RGB", (8, 8), (100, 100, 100)).save(td / "views" / f"{v}.png")
            (td / "meta.json").write_text(json.dumps({"filter": {"single": True}}), encoding="utf-8")
            qc_out = root / "qc.json"

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(sys, "argv", ["qc_taskset.py", "--ids", str(ids_file), "--out", str(qc_out)]), \
                 patch.object(qc_taskset, "do_one", return_value={
                     "ok": False, "issues": ["framing"], "note": "small",
                     "view_hashes": qc_taskset._views_hashes(str(td)),
                 }), \
                 contextlib.redirect_stdout(io.StringIO()):
                qc_taskset.main()  # Should NOT raise SystemExit

            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")), \
                 patch.object(sys, "argv", ["qc_taskset.py", "--ids", str(ids_file), "--out", str(qc_out), "--force"]), \
                 patch.object(qc_taskset, "do_one", return_value={"ok": None, "issues": ["vlm_err"], "note": "timeout"}), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx_qc:
                    qc_taskset.main()
                self.assertEqual(ctx_qc.exception.code, 1)

            # Stage 1 & Stage 2 completeness validators
            with patch.object(C, "ROOT", str(root)), \
                 patch.object(C, "TASKS_DIR", str(root / "data" / "tasks")):
                # Missing rig_precleaned before verification -> Stage 1 error
                (td / "meta.json").write_text(json.dumps({
                    "filter": {"single": True},
                    "orientation": {"done": True},
                    "candidate_names_ready": True,
                }), encoding="utf-8")
                (td / "work" / "parts").mkdir(parents=True)
                (td / "work" / "parts" / "candidate_names.json").write_text('{"a":"b"}', encoding="utf-8")
                pending, failed = C.verify_stage1_state(["task1"])
                self.assertEqual(pending, 0)
                self.assertEqual(len(failed), 1)
                self.assertIn("fix_rig_widgets", failed[0][1])

                # With rig_precleaned=True -> Stage 1 cleanly reports pending=1, failed=[]
                (td / "meta.json").write_text(json.dumps({
                    "filter": {"single": True},
                    "orientation": {"done": True},
                    "rig_precleaned": True,
                    "candidate_names_ready": True,
                }), encoding="utf-8")
                pending, failed = C.verify_stage1_state(["task1"])
                self.assertEqual((pending, failed), (1, []))

                # Stage 2 validator catches missing parts_labeled and non-boolean QC, then passes when complete
                (td / "meta.json").write_text(json.dumps({
                    "filter": {"single": True},
                    "orientation": {"done": True},
                    "names_verified": True,
                    "parts": [{"name": "body"}, {"name": "leg"}],
                }), encoding="utf-8")
                (td / "parts").mkdir(parents=True)
                for nm in ("body", "leg"):
                    (td / "parts" / f"{nm}.png").write_bytes(b"png")
                s2_errs = C.verify_stage2_state(["task1"], qc_path=str(qc_out))
                self.assertTrue(len(s2_errs) >= 1)

                (td / "parts_labeled").mkdir(parents=True)
                for nm in ("body", "leg"):
                    (td / "parts_labeled" / f"{nm}.png").write_bytes(b"png")
                C.save_json({"task1": {"ok": True, "issues": []}}, str(qc_out))
                self.assertEqual(C.verify_stage2_state(["task1"], qc_path=str(qc_out)), [])


if __name__ == "__main__":
    unittest.main()
