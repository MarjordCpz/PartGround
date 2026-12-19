"""Offline Viewer security, protocol-filtering, prompt-rendering, and aggregation regressions."""
import builtins
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlencode


def load_viewer():
    path = Path(__file__).resolve().parent / "server.py"
    spec = importlib.util.spec_from_file_location("partground_viewer_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VIEWER = load_viewer()


class ViewerSecurityAndProtocolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="viewer_security_")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root = base / "project"
        self.outside = base / "project-private"
        self.static = self.root / "viewer" / "static"
        self.outside.mkdir()
        self.write(self.outside / "resource.txt", "outside-only fixture")
        self.write(self.outside / "meta.json", {"name": "outside-only fixture", "parts": [{"name": "body"}]})
        self.write(self.outside / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "headline": {"iou_global": 0.99},
            "marker": "outside-only fixture",
        })
        self.write(self.outside / "run_log.json", {"success": True, "marker": "outside-only fixture"})

        self.write(self.static / "index.html", "inside static")
        self.write(self.root / "viewer" / "resource.txt", "outside static fixture")
        self.write(self.root / "data" / "image.png", "inside image")

        task = self.root / "data" / "tasks" / "task-one"
        self.write(task / "meta.json", {
            "name": "inside task",
            "cat": "chair",
            "tier": "T1",
            "group": "家具",
            "source_blend": "/secret/gt.blend",
            "parts": [
                {"name": "body", "materials": ["brushed_steel", "rubber", "glass"], "dims": [9.87, 1.0, 0.005], "center": [1, 2, 3]},
                {"name": "Right eye", "materials": ["abs_plastic"], "dims": [0.12, 0.04, 0.03], "center": [4, 5, 6]},
            ],
        })
        for view in ("front", "side", "top"):
            self.write(task / "views" / f"{view}.png", f"view-{view}")
        for part_name in ("body", "Right eye"):
            self.write(task / "parts_labeled" / f"{part_name}.png", f"labeled-{part_name}")

        # 3-level layout: runs/<model>/<task>/<track>
        self.run_3lvl = self.root / "runs" / "model-a" / "task-one" / "A1"
        blend_bytes = b"scene-bytes-3lvl"
        blend_sha = hashlib.sha256(blend_bytes).hexdigest()
        (self.run_3lvl).mkdir(parents=True)
        (self.run_3lvl / "output.blend").write_bytes(blend_bytes)
        self.write(self.run_3lvl / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "gen_blend_sha256": blend_sha,
            "run_id": "run-3lvl-1",
            "headline": {"iou_global": 0.4, "SQ": 0.2, "part_f1@iou0.5": 0.1, "mPart_F1": 0.12},
            "L1": {"chamfer": 0.08},
            "marker": "inside scores 3lvl",
        })
        self.write(self.run_3lvl / "run_log.json", {
            "success": True,
            "run_id": "run-3lvl-1",
            "artifact_sha256": blend_sha,
            "wall_s": 120.0,
            "marker": "inside log",
        })
        # Internal workspace_* inside 3-level run directory must never be scanned as a 4-level run
        ws_nested = self.run_3lvl / "workspace_A1_tmp" / "A1"
        self.write(ws_nested / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "headline": {"iou_global": 0.99},
        })
        self.write(ws_nested / "run_log.json", {"success": True})

        # 4-level layout: runs/<model>/<condition>/<task>/<track>
        self.run_4lvl = self.root / "runs" / "model-b" / "agent_baseline_r1" / "task-one" / "A2"
        self.write(self.run_4lvl / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "headline": {"iou_global": 0.6, "SQ": 0.3, "part_f1@iou0.5": 0.2, "mPart_F1": 0.22},
            "L1": {"chamfer": 0.05},
            "marker": "inside scores 4lvl",
        })
        self.write(self.run_4lvl / "run_log.json", {"success": True, "wall_s": 180.0})

        self.start_patch(patch.object(VIEWER, "ROOT", str(self.root)))
        self.start_patch(patch.object(VIEWER, "STATIC", str(self.static)))
        self.start_patch(patch.object(VIEWER, "RUNS_ROOT", "runs"))
        self.start_patch(patch.object(VIEWER, "REQUIRED_PROTOCOL", VIEWER.EVALUATION_VERSION))
        self.start_patch(patch("mimetypes.guess_type", return_value=("application/octet-stream", None)))

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) if isinstance(value, dict) else value, encoding="utf-8")

    def request(self, target):
        handler = object.__new__(VIEWER.H)
        handler.path = target
        handler.wfile = io.BytesIO()
        response = {"headers": {}}
        handler.send_response = lambda code: response.update(code=code)
        handler.send_header = lambda key, value: response["headers"].update({key: value})
        handler.end_headers = lambda: None
        real_open = builtins.open
        outside_reads = []

        def guarded_open(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                resolved = os.path.realpath(path)
                if os.path.commonpath((str(self.root), resolved)) != str(self.root):
                    outside_reads.append(resolved)
                    raise AssertionError(f"Viewer attempted an out-of-root file read: {resolved}")
            return real_open(path, *args, **kwargs)

        with patch("builtins.open", guarded_open):
            handler.do_GET()
        self.assertEqual(outside_reads, [])
        self.assertNotIn("Access-Control-Allow-Origin", response["headers"])
        response["body"] = handler.wfile.getvalue()
        self.assertNotIn(b"outside-only fixture", response["body"])
        return response

    def test_normal_files_and_static_pages(self):
        for route in ("/img", "/glb", "/file"):
            with self.subTest(route=route):
                response = self.request(route + "?p=data/image.png")
                self.assertEqual((response["code"], response["body"]), (200, b"inside image"))
        for route in ("/", "/index.html"):
            self.assertEqual(self.request(route)["body"], b"inside static")

    def test_resource_paths_reject_traversal_prefix_and_external_symlinks(self):
        (self.root / "external").symlink_to(self.outside, target_is_directory=True)
        paths = (
            "../project-private/resource.txt",
            str(self.outside / "resource.txt"),
            "external/resource.txt",
            "data/../../project-private/resource.txt",
            "bad\0path",
            "data",
        )
        for route in ("/img", "/glb", "/file"):
            for path in paths:
                with self.subTest(route=route, path=path):
                    self.assertEqual(self.request(route + "?" + urlencode({"p": path}))["code"], 404)

    def test_static_paths_cannot_escape_the_static_directory(self):
        (self.static / "external.txt").symlink_to(self.outside / "resource.txt")
        for path in ("/../resource.txt", "/%2e%2e/resource.txt", "/..%2fresource.txt",
                     "/../../../project-private/resource.txt", "/external.txt"):
            with self.subTest(path=path):
                self.assertEqual(self.request(path)["code"], 404)
        index = self.static / "index.html"
        index.unlink()
        index.symlink_to(self.outside / "resource.txt")
        self.assertEqual(self.request("/")["code"], 404)

    def test_3level_and_4level_job_routes_and_labeled_parts(self):
        self.assertEqual(VIEWER.EVALUATION_VERSION, "partground-eval-v1")
        r3 = self.request("/api/job?m=model-a&t=task-one&k=A1")
        self.assertEqual(r3["code"], 200)
        self.assertEqual(r3["headers"].get("X-Content-Type-Options"), "nosniff")
        d3 = json.loads(r3["body"])
        self.assertEqual(d3["scores"]["marker"], "inside scores 3lvl")
        self.assertEqual(len(d3["parts_labeled"]), 2)
        self.assertIn("data/tasks/task-one/parts_labeled/Right eye.png",
                      [p["path"] for p in d3["parts_labeled"]])
        self.assertNotIn("source_blend", d3["task_meta"])
        self.assertNotIn("center", json.dumps(d3["task_meta"]))
        self.assertIn("brushed_steel", json.dumps(d3["task_meta"]))

        r4 = self.request("/api/job?m=model-b&c=agent_baseline_r1&t=task-one&k=A2")
        self.assertEqual(r4["code"], 200)
        d4 = json.loads(r4["body"])
        self.assertEqual(d4["scores"]["marker"], "inside scores 4lvl")
        self.assertEqual(d4["group_id"], "model-b/agent_baseline_r1")
        self.assertNotIn("source_blend", d4["task_meta"])
        self.assertNotIn("center", json.dumps(d4["task_meta"]))
        self.assertNotIn("brushed_steel", json.dumps(d4["task_meta"]))
        self.assertEqual(d4["task_meta"]["parts"], [{"name": "body"}, {"name": "Right eye"}])

        jobs = json.loads(self.request("/api/jobs")["body"])
        self.assertEqual(len(jobs), 2)
        self.assertEqual({j["group_id"] for j in jobs}, {"model-a", "model-b/agent_baseline_r1"})

    def test_real_prompt_rendering_replaces_all_placeholders_and_appends_workflow(self):
        a1_resp = self.request("/api/prompt?task=task-one&track=A1")
        self.assertEqual(a1_resp["code"], 200)
        a1_prompt = json.loads(a1_resp["body"])["prompt"]
        for placeholder in ("{INPUT_DESC}", "{PART_REQUIREMENT}", "{VISUAL_ROUNDS}"):
            self.assertNotIn(placeholder, a1_prompt)
        self.assertIn("最多做 1 次视觉自查", a1_prompt)
        self.assertIn("## 本次实验配置", a1_prompt)
        self.assertIn("brushed_steel, rubber, glass", a1_prompt)
        self.assertIn("约 9.87 × 1.00 × 0.005 m", a1_prompt)
        self.assertNotIn("/secret/gt.blend", a1_prompt)

        a2_resp = self.request("/api/prompt?task=task-one&track=A2&visual_rounds=3")
        self.assertEqual(a2_resp["code"], 200)
        a2_prompt = json.loads(a2_resp["body"])["prompt"]
        for placeholder in ("{INPUT_DESC}", "{PART_REQUIREMENT}", "{VISUAL_ROUNDS}"):
            self.assertNotIn(placeholder, a2_prompt)
        self.assertIn("最多做 3 次视觉自查", a2_prompt)
        self.assertIn("parts_labeled/", a2_prompt)
        self.assertNotIn("brushed_steel", a2_prompt)
        self.assertNotIn("9.87", a2_prompt)

    def test_leaderboard_filters_mismatched_protocol_provenance_failed_runs_and_uses_median_chamfer(self):
        # Valid tasks under model-a/A1: chamfer = [0.08, 0.10, 0.90] => median = 0.10, mean = 0.36
        # iou_global = [0.40, 0.50, 0.90] => mean = 0.60
        for idx, (iou, cd) in enumerate([(0.50, 0.10), (0.90, 0.90)], start=2):
            d = self.root / "runs" / "model-a" / f"task-{idx}" / "A1"
            self.write(d / "scores.json", {
                "evaluation_protocol": VIEWER.EVALUATION_VERSION,
                "headline": {
                    "iou_global": iou,
                    "part_f1_by_threshold": {
                        "0.1": {"f1": 0.4},
                        "0.25": {"f1": 0.3},
                        "0.5": {"f1": 0.2},
                        "0.75": {"f1": 0.1},
                    },
                },
                "L1": {"chamfer": cd},
            })
            self.write(d / "run_log.json", {"success": True, "wall_s": 60.0})

        # Mismatched evaluation_protocol must be excluded
        wrong_proto = self.root / "runs" / "model-a" / "task-other-proto" / "A1"
        self.write(wrong_proto / "scores.json", {
            "evaluation_protocol": "other-eval-protocol",
            "headline": {"iou_global": 0.0},
            "L1": {"chamfer": 50.0},
        })
        self.write(wrong_proto / "run_log.json", {"success": True})

        # Bidirectional run_id checks: mismatch or one-sided presence must be excluded
        mismatch_run = self.root / "runs" / "model-a" / "task-mismatch-run" / "A1"
        self.write(mismatch_run / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "run_id": "run-alpha",
            "headline": {"iou_global": 0.0},
            "L1": {"chamfer": 60.0},
        })
        self.write(mismatch_run / "run_log.json", {"success": True, "run_id": "run-beta"})

        missing_score_run_id = self.root / "runs" / "model-a" / "task-missing-score-runid" / "A1"
        self.write(missing_score_run_id / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "headline": {"iou_global": 0.0},
            "L1": {"chamfer": 65.0},
        })
        self.write(missing_score_run_id / "run_log.json", {"success": True, "run_id": "run-logged"})

        missing_score_sha = self.root / "runs" / "model-a" / "task-missing-score-sha" / "A1"
        self.write(missing_score_sha / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "headline": {"iou_global": 0.0},
            "L1": {"chamfer": 68.0},
        })
        self.write(missing_score_sha / "run_log.json", {"success": True, "artifact_sha256": "a" * 64})

        # Mismatched gen_blend_sha256 vs output.blend on disk must be excluded
        mismatch_sha = self.root / "runs" / "model-a" / "task-mismatch-sha" / "A1"
        mismatch_sha.mkdir(parents=True)
        (mismatch_sha / "output.blend").write_bytes(b"current-scene-bytes")
        self.write(mismatch_sha / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "gen_blend_sha256": "0" * 64,
            "headline": {"iou_global": 0.0},
            "L1": {"chamfer": 70.0},
        })
        self.write(mismatch_sha / "run_log.json", {"success": True})

        # Failed run (success=False) must be excluded
        failed_dir = self.root / "runs" / "model-a" / "task-failed" / "A1"
        self.write(failed_dir / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "headline": {"iou_global": 0.0},
            "L1": {"chamfer": 99.0},
        })
        self.write(failed_dir / "run_log.json", {"success": False})

        # Errored score file must be excluded from metric aggregation
        err_dir = self.root / "runs" / "model-a" / "task-errored" / "A1"
        self.write(err_dir / "scores.json", {
            "evaluation_protocol": VIEWER.EVALUATION_VERSION,
            "error": "gen export failed",
            "headline": None,
        })
        self.write(err_dir / "run_log.json", {"success": True})

        ov = json.loads(self.request("/api/overview")["body"])
        grp = ov["group_summaries"]["model-a|A1"]
        self.assertEqual(grp["n"], 3)
        self.assertAlmostEqual(grp["chamfer"], 0.10, places=4)
        self.assertEqual(grp["aggregation"]["chamfer"], "median")
        self.assertAlmostEqual(grp["iou_global"], 0.60, places=4)
        self.assertEqual(grp["aggregation"]["iou_global"], "mean")
        # task-one has mPart_F1=0.12, task-2 and task-3 backfill mPart_F1=(0.4+0.3+0.2+0.1)/4=0.25 => mean = 0.62/3 = 0.2067
        self.assertAlmostEqual(grp["mPart_F1"], 0.2067, places=4)

        board = {row["group_id"] + "|" + row["track"]: row
                 for row in json.loads(self.request("/api/leaderboard")["body"])}
        row = board["model-a|A1"]
        self.assertEqual(row["n_runs"], 10)
        self.assertEqual(row["n_success"], 9)
        self.assertEqual(row["n"], 3)
        self.assertAlmostEqual(row["chamfer"], 0.10, places=4)
        self.assertAlmostEqual(row["iou_global"], 0.60, places=4)

    def test_frontend_static_html_uses_headline_material_fields_and_part_stem_sanitizer(self):
        real_html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        for expected in (
            "B_material",
            "B_material_area",
            "B_material_coverage",
            "mean_dE00",
            "mean_dr_oct",
            "mean_dm",
            "mPart_F1",
            "const esc =",
            "setSelectionRange",
            "state.iouBin === 19",
            "replace(/[^A-Za-z0-9._-]/g, \"_\")",
        ):
            self.assertIn(expected, real_html)
        self.assertNotIn("B1_existence", real_html)
        self.assertNotIn("L3", real_html)

    def test_all_query_identifiers_reject_path_components(self):
        invalid = ("..", "../project-private", str(self.outside), "nested/name", "back\\slash", "bad\0name")
        normal = {"m": "model-b", "c": "agent_baseline_r1", "t": "task-one", "k": "A2"}
        for field in normal:
            for value in invalid:
                with self.subTest(field=field, value=value):
                    params = dict(normal, **{field: value})
                    self.assertEqual(self.request("/api/job?" + urlencode(params))["code"], 404)
        for value in invalid:
            for field in ("task", "track", "workflow"):
                params = dict({"task": "task-one", "track": "A1", "workflow": "baseline"}, **{field: value})
                self.assertEqual(self.request("/api/prompt?" + urlencode(params))["code"], 404)

    def test_symlinked_task_and_run_directories_are_rejected(self):
        (self.root / "data" / "tasks" / "external").symlink_to(self.outside, target_is_directory=True)
        (self.run_3lvl.parent / "external").symlink_to(self.outside, target_is_directory=True)
        (self.root / "runs" / "external").symlink_to(self.outside, target_is_directory=True)
        for target in (
            "/api/job?m=model-a&t=task-one&k=external",
            "/api/job?m=external&t=task-one&k=A1",
            "/api/prompt?task=external&track=A1",
        ):
            with self.subTest(target=target):
                self.assertEqual(self.request(target)["code"], 404)

    def test_external_symlink_files_are_not_read_by_details_or_aggregates(self):
        for directory in (self.run_3lvl, self.run_4lvl):
            for name in ("scores.json", "run_log.json"):
                (directory / name).unlink()
                (directory / name).symlink_to(self.outside / name)
        self.assertEqual(self.request("/api/job?m=model-a&t=task-one&k=A1")["code"], 200)
        self.assertEqual(self.request("/api/job?m=model-b&c=agent_baseline_r1&t=task-one&k=A2")["code"], 200)

        meta = self.root / "data" / "tasks" / "task-one" / "meta.json"
        meta.unlink()
        meta.symlink_to(self.outside / "meta.json")
        self.assertEqual(self.request("/api/prompt?task=task-one&track=A1")["code"], 404)

        (self.root / "data" / "taskset.json").symlink_to(self.outside / "meta.json")
        for route in ("/api/jobs", "/api/overview", "/api/leaderboard"):
            self.assertEqual(self.request(route)["code"], 200)

    def test_in_root_symlinks_remain_readable(self):
        (self.root / "internal.png").symlink_to(self.root / "data" / "image.png")
        response = self.request("/img?p=internal.png")
        self.assertEqual((response["code"], response["body"]), (200, b"inside image"))
        self.write(self.static / "page.html", "inside linked static")
        (self.static / "index.html").unlink()
        (self.static / "index.html").symlink_to(self.static / "page.html")
        self.assertEqual(self.request("/")["body"], b"inside linked static")

    def test_unsafe_mime_downgrade_nosniff_and_generic_500_response(self):
        self.write(self.root / "runs" / "payload.svg", "<svg onload=alert(1)></svg>")
        self.write(self.root / "runs" / "payload.html", "<script>alert(1)</script>")
        self.write(self.root / "runs" / "payload.xslt", "<xsl:stylesheet/>")
        self.write(self.root / "runs" / "script.py", "import bpy\n")

        def real_guess(path):
            s = str(path)
            if s.endswith(".svg"):
                return ("image/svg+xml", None)
            if s.endswith(".html"):
                return ("text/html", None)
            if s.endswith(".xslt"):
                return ("application/xslt+xml", None)
            if s.endswith(".png"):
                return ("image/png", None)
            if s.endswith(".py"):
                return ("text/x-python", None)
            return ("application/octet-stream", None)

        with patch("mimetypes.guess_type", side_effect=real_guess):
            for unsafe_rel in ("runs/payload.svg", "runs/payload.html", "runs/payload.xslt"):
                for route in ("/img", "/file"):
                    r = self.request(f"{route}?p={unsafe_rel}")
                    self.assertEqual(r["code"], 200)
                    self.assertEqual(r["headers"].get("Content-Type"), "application/octet-stream")
                    self.assertEqual(r["headers"].get("Content-Disposition"), "attachment")
                    self.assertEqual(r["headers"].get("X-Content-Type-Options"), "nosniff")

            r_png = self.request("/img?p=data/image.png")
            self.assertEqual(r_png["headers"].get("Content-Type"), "image/png")
            self.assertNotIn("Content-Disposition", r_png["headers"])
            self.assertEqual(r_png["headers"].get("X-Content-Type-Options"), "nosniff")

            r_py = self.request("/file?p=runs/script.py")
            self.assertEqual(r_py["headers"].get("Content-Type"), "text/x-python")
            self.assertNotIn("Content-Disposition", r_py["headers"])

        with patch.object(VIEWER, "scan_jobs", side_effect=RuntimeError("/secret/internal/path")):
            err_resp = self.request("/api/jobs")
        self.assertEqual(err_resp["code"], 500)
        self.assertEqual(json.loads(err_resp["body"]), {"error": "internal server error"})

    def test_sensitive_paths_return_403_and_nan_json_and_part_image_fallbacks(self):
        sensitive_files = (
            ".env",
            ".git/config",
            ".codex/state.json",
            "runs/model-a/task-one/A1/workspace_A1_tmp/gen.py",
            "runs/model-a/task-one/A1/kimi_home/config.toml",
            "data/gt/task-one/gt.blend",
            "data/gt/task-one/manifest.json",
            "runs/credentials.json",
            "runs/oauth_token.json",
            "runs/server.pem",
            "runs/private.key",
        )
        for rel in sensitive_files:
            self.write(self.root / rel, "sensitive-fixture")
            for route in ("/img", "/glb", "/file"):
                with self.subTest(rel=rel, route=route):
                    resp = self.request(route + "?" + urlencode({"p": rel}))
                    self.assertEqual(resp["code"], 403)
                    self.assertNotIn(b"sensitive-fixture", resp["body"])

        # In-root symlink targeting data/gt must also return 403
        (self.root / "runs" / "sneaky_gt_link.blend").symlink_to(self.root / "data" / "gt" / "task-one" / "gt.blend")
        self.assertEqual(self.request("/glb?p=runs/sneaky_gt_link.blend")["code"], 403)

        # Workspace segment rejected in job_detail
        self.assertEqual(self.request("/api/job?m=workspace_x&t=task-one&k=A1")["code"], 404)

        # Fallback gt_part_img_dir to parts_labeled when data/tasks/<task>/parts is absent, plus gen_parts_map
        self.write(self.run_3lvl / "parts" / "parts_map.json", {"Right eye": "Right_eye_01.png", "bad": "../escape.png"})
        detail_no_parts = json.loads(self.request("/api/job?m=model-a&t=task-one&k=A1")["body"])
        self.assertEqual(detail_no_parts["gt_part_img_dir"], "data/tasks/task-one/parts_labeled")
        self.assertEqual(detail_no_parts["gen_parts_map"], {"Right eye": "Right_eye_01.png"})

        # When data/tasks/<task>/parts exists, gt_part_img_dir uses data/tasks/<task>/parts
        self.write(self.root / "data" / "tasks" / "task-one" / "parts" / "body.png", "raw-part-img")
        detail_with_parts = json.loads(self.request("/api/job?m=model-a&t=task-one&k=A1")["body"])
        self.assertEqual(detail_with_parts["gt_part_img_dir"], "data/tasks/task-one/parts")

        # NaN / Inf values in JSON payloads serialize cleanly to null without breaking JSON.parse
        with patch.object(VIEWER, "scan_jobs", return_value=[{"iou_global": float("nan"), "chamfer": float("inf")}]):
            nan_resp = self.request("/api/jobs")
        self.assertEqual(nan_resp["code"], 200)
        self.assertEqual(json.loads(nan_resp["body"]), [{"iou_global": None, "chamfer": None}])


if __name__ == "__main__":
    unittest.main()
