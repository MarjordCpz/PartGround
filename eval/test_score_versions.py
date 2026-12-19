"""Unit tests for protocol versioning, multi-layer run layouts, error caching, and artifact identity."""
import hashlib
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_eval_v2_watch as watcher


class ScoreVersionTests(unittest.TestCase):
    def make_run(self, root, task, protocol, condition=None, blend_bytes=b"fixture",
                 run_id=None, artifact_sha256=None, bind_identity=False, sq=0.9, success=True):
        if condition is None:
            run = root / "runs" / "model" / task / "A2"
        else:
            run = root / "runs" / "model" / condition / task / "A2"
        run.mkdir(parents=True, exist_ok=True)
        (run / "output.blend").write_bytes(blend_bytes)
        log = {"success": success, "wall_s": 1}
        if run_id is not None:
            log["run_id"] = run_id
        if artifact_sha256 is not None:
            log["artifact_sha256"] = artifact_sha256
        (run / "run_log.json").write_text(json.dumps(log), encoding="utf-8")
        score = {
            "task_id": task,
            "evaluation_protocol": protocol,
            "headline": {
                "iou_global": 0.5,
                "SQ": sq,
                "RQ": 1.0,
                "PQ": sq,
                "part_f1@iou0.10": 0.8,
                "part_f1@iou0.25": 0.6,
                "part_f1@iou0.5": 0.4,
                "part_f1@iou0.75": 0.2,
                "mPart_F1": 0.5,
                "B_material": 0.7,
                "delta_auc": 0.6,
                "expen_mean": 0.01,
                "contact_f_auc": 0.55,
            },
            "L1": {"chamfer": 0.1},
        }
        if bind_identity:
            score["gen_blend_sha256"] = hashlib.sha256(blend_bytes).hexdigest()
            if run_id is not None:
                score["run_id"] = run_id
        (run / "scores.json").write_text(json.dumps(score), encoding="utf-8")
        return run

    def test_mismatched_protocol_scores_excluded_unless_rescore_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            other = self.make_run(root, "task_other", "protocol-a")
            self.make_run(root, "task_current", watcher.EVALUATION_VERSION)
            with patch.multiple(watcher, ROOT=str(root), RUNS_V="runs", TASK_IDS=None,
                                REQUIRED_PROTOCOL=watcher.EVALUATION_VERSION,
                                RESCORE=False), patch.object(watcher, "has_gt", return_value=True):
                rows = watcher.aggregate(2)
                self.assertEqual(rows[0]["n_valid"]["SQ"], 1)
                self.assertEqual(rows[0]["n_excluded_protocol"], 1)
                self.assertEqual(watcher.scan_todo(), [])
                with patch.object(watcher, "RESCORE", True):
                    self.assertEqual(watcher.scan_todo(), [str(other)])

                # Same-protocol scores.json carrying an error field or corrupted/non-dict JSON
                # must not be skipped by scan_todo() in default mode.
                errored = self.make_run(root, "task_errored", watcher.EVALUATION_VERSION)
                (errored / "scores.json").write_text(json.dumps({
                    "task_id": "task_errored",
                    "evaluation_protocol": watcher.EVALUATION_VERSION,
                    "error": "gen export failed",
                    "headline": None,
                }), encoding="utf-8")
                corrupted = self.make_run(root, "task_corrupted", watcher.EVALUATION_VERSION)
                (corrupted / "scores.json").write_text("{truncated-json", encoding="utf-8")
                nondict = self.make_run(root, "task_nondict", watcher.EVALUATION_VERSION)
                (nondict / "scores.json").write_text("[1, 2, 3]", encoding="utf-8")
                self.assertEqual(
                    watcher.scan_todo(),
                    sorted([str(errored), str(corrupted), str(nondict)]),
                )

    def test_rescore_creates_backup_and_records_artifact_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = self.make_run(root, "task", "protocol-a", blend_bytes=b"blend-data", run_id="run-42")
            saved_initial = (run / "scores.json").read_bytes()

            def fake_run(command, **kwargs):
                destination = Path(command[command.index("--out") + 1])
                destination.write_text(json.dumps({
                    "task_id": "task",
                    "evaluation_protocol": watcher.EVALUATION_VERSION,
                    "headline": {"SQ": 0.2},
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(watcher, "ROOT", str(root)), patch.object(watcher.subprocess, "run", side_effect=fake_run):
                _, status = watcher.eval_one(str(run))
            self.assertEqual(status, "ok")
            backups = list(run.glob("scores.previous-*.json"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), saved_initial)
            saved = json.loads((run / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["headline"]["SQ"], 0.2)
            self.assertEqual(saved["run_id"], "run-42")
            self.assertEqual(saved["gen_blend_sha256"], hashlib.sha256(b"blend-data").hexdigest())

    def test_failed_rescore_preserves_existing_score_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = self.make_run(root, "task", "protocol-a")
            saved_initial = (run / "scores.json").read_bytes()
            with patch.object(watcher, "ROOT", str(root)), patch.object(watcher.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="failed")):
                _, status = watcher.eval_one(str(run))
            self.assertTrue(status.startswith("fail:"))
            self.assertEqual((run / "scores.json").read_bytes(), saved_initial)

    def test_invalid_pending_outputs_preserve_existing_score_file(self):
        cases = [
            ("headline-error", {"evaluation_protocol": watcher.EVALUATION_VERSION,
                                "headline": {"error": "metric pipeline failed"}}, 0),
            ("top-level-error", {"evaluation_protocol": watcher.EVALUATION_VERSION,
                                 "headline": {"SQ": 0.2}, "error": "failed"}, 0),
            ("wrong-version", {"evaluation_protocol": "protocol-b", "headline": {"SQ": 0.2}}, 0),
            ("nonzero-exit", {"evaluation_protocol": watcher.EVALUATION_VERSION,
                              "headline": {"SQ": 0.2}}, 1),
            ("non-object", [], 0),
            ("malformed-json", "{truncated", 0),
        ]
        for name, output, returncode in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run = self.make_run(root, "task", "protocol-a")
                saved_initial = (run / "scores.json").read_bytes()

                def fake_run(command, **kwargs):
                    destination = Path(command[command.index("--out") + 1])
                    destination.write_text(output if isinstance(output, str) else json.dumps(output),
                                           encoding="utf-8")
                    return SimpleNamespace(returncode=returncode, stdout="", stderr="")

                with patch.object(watcher, "ROOT", str(root)), \
                     patch.object(watcher.subprocess, "run", side_effect=fake_run):
                    _, status = watcher.eval_one(str(run))
                self.assertTrue(status.startswith("fail:"), status)
                self.assertEqual((run / "scores.json").read_bytes(), saved_initial)
                self.assertEqual(list(run.glob("scores.previous-*.json")), [])

    def test_wall_times_and_strict_boolean_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wall_times = [10, 20, 30, 100, None, -1, float("nan"), float("inf"), True, "20"]
            for index, value in enumerate(wall_times):
                run = self.make_run(root, str(index), watcher.EVALUATION_VERSION)
                log = {"success": True}
                if value is not None:
                    log["wall_s"] = value
                (run / "run_log.json").write_text(json.dumps(log), encoding="utf-8")
            # Non-boolean truthy success values must not count as succeeded executions.
            self.make_run(root, "nonbool_str", watcher.EVALUATION_VERSION, success="true")
            self.make_run(root, "nonbool_int", watcher.EVALUATION_VERSION, success=1)
            with patch.multiple(watcher, ROOT=str(root), RUNS_V="runs", TASK_IDS=None,
                                REQUIRED_PROTOCOL=watcher.EVALUATION_VERSION), \
                 patch.object(watcher, "has_gt", return_value=True):
                row = watcher.aggregate(len(wall_times))[0]
            self.assertEqual(row["n_success"], len(wall_times))
            self.assertEqual(row["n_scored"], len(wall_times))
            self.assertEqual(row["n_wall_valid"], 4)
            self.assertEqual(row["wall_mean_s"], 40.0)
            self.assertEqual(row["wall_median_s"], 25.0)

    def test_workspace_exclusion_bidirectional_identity_and_category_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 3-layer leaf run containing an inner workspace_0 subdir with output.blend
            r_three = self.make_run(root, "task_three", watcher.EVALUATION_VERSION,
                                    blend_bytes=b"three-blend", run_id="r3", bind_identity=True, sq=0.6)
            ws_inner = r_three / "workspace_0"
            ws_inner.mkdir()
            (ws_inner / "output.blend").write_bytes(b"inner-scratch")

            # 4-layer runs
            r_base = self.make_run(root, "task_a", watcher.EVALUATION_VERSION,
                                   condition="baseline", blend_bytes=b"initial-blend",
                                   run_id="r1", bind_identity=False, sq=0.3)
            r_skill = root / "runs" / "model" / "full_skill" / "task_a" / "A2"
            r_skill.mkdir(parents=True)
            (r_skill / "output.blend").write_bytes(b"corrupt-blend")
            (r_skill / "run_log.json").write_text(json.dumps({"success": True, "run_id": "r2"}),
                                                  encoding="utf-8")

            manifest_dir = root / "manifests"
            manifest_dir.mkdir()
            (manifest_dir / "task_a.json").write_text(json.dumps({
                "task_id": "task_a",
                "cat": "chair",
                "parts": [{"name": "seat"}, {"name": "back"}, {"name": "legs"}],
            }), encoding="utf-8")
            (manifest_dir / "task_extra_ref.json").write_text(json.dumps({
                "task_id": "task_extra_ref",
                "cat": "table",
                "parts": [{"name": f"p{i}"} for i in range(9)],
            }), encoding="utf-8")

            with self.assertRaises(ValueError):
                watcher.load_manifest_index(str(root / "missing_manifests"))

            with patch.multiple(watcher, ROOT=str(root), RUNS_V="runs",
                                TASK_IDS={"task_a", "task_three"},
                                REQUIRED_PROTOCOL=watcher.EVALUATION_VERSION,
                                RESCORE=False), \
                 patch.object(watcher, "has_gt", return_value=True):
                # r_base has run_log.run_id="r1" while scores.json lacks run_id -> queued alongside r_skill;
                # inner workspace_0 under r_three is never treated as a 4-layer run dir.
                self.assertEqual(watcher.scan_todo(), sorted([str(r_base), str(r_skill)]))

                # Failed evaluation writes eval_error.json (with evaluation_protocol) and skips unchanged blend.
                with patch.object(watcher.subprocess, "run",
                                  return_value=SimpleNamespace(returncode=1, stdout="", stderr="export failed")):
                    _, err_status = watcher.eval_one(str(r_skill))
                self.assertTrue(err_status.startswith("fail:"))
                err_doc = json.loads((r_skill / "eval_error.json").read_text(encoding="utf-8"))
                self.assertEqual(err_doc["evaluation_protocol"], watcher.EVALUATION_VERSION)
                self.assertEqual(watcher.scan_todo(), [str(r_base)])

                # Updating output.blend in r_skill invalidates eval_error.json and re-queues r_skill.
                time.sleep(0.002)
                (r_skill / "output.blend").write_bytes(b"repaired-blend-bytes")
                self.assertEqual(watcher.scan_todo(), sorted([str(r_base), str(r_skill)]))

                def fake_ok(command, **kwargs):
                    dest = Path(command[command.index("--out") + 1])
                    dest.write_text(json.dumps({
                        "task_id": "task_a",
                        "evaluation_protocol": watcher.EVALUATION_VERSION,
                        "headline": {"iou_global": 0.6, "SQ": 0.75, "part_f1@iou0.5": 0.5,
                                     "mPart_F1": 0.55, "RQ": 1.0, "PQ": 0.75,
                                     "B_material": 0.8, "delta_auc": 0.7,
                                     "expen_mean": 0.01, "contact_f_auc": 0.6},
                        "L1": {"chamfer": 0.05},
                    }), encoding="utf-8")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                with patch.object(watcher.subprocess, "run", side_effect=fake_ok):
                    _, ok_status = watcher.eval_one(str(r_skill))
                self.assertEqual(ok_status, "ok")
                self.assertFalse((r_skill / "eval_error.json").exists())

                mindex = watcher.load_manifest_index(str(manifest_dir))
                rows = watcher.aggregate(2, manifest_index=mindex)
                by_model = {r["model"]: r for r in rows}
                self.assertEqual(set(by_model), {"model", "model/baseline", "model/full_skill"})
                self.assertEqual(by_model["model/baseline"]["n_scored"], 0)
                self.assertEqual(by_model["model/baseline"]["n_excluded_protocol"], 1)
                self.assertEqual(by_model["model/full_skill"]["n_scored"], 1)
                furn = by_model["model/full_skill"]["by_category"]["Furniture"]
                self.assertEqual(furn["n_scored"], 1)
                self.assertEqual(furn["eval_mean_parts"], 3.0)
                self.assertEqual(furn["ref_mean_parts"], 6.0)
                watcher.write_board(rows)
                md = (root / "runs" / "LEADERBOARD.md").read_text(encoding="utf-8")
                self.assertIn("CD↓", md)
                self.assertIn("excluded_protocol_mismatch", md)
                self.assertIn("Furniture", md)


if __name__ == "__main__":
    unittest.main()
