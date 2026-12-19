"""Unit tests for object-level paired bootstrap intervals and signed-rank tests."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation_protocol import EVALUATION_VERSION
from paired_bootstrap import (bootstrap_difference, compare_conditions, index_records,
                              load_condition, main)


def score(sq=None, cd=None, protocol=EVALUATION_VERSION, **headline):
    return {"evaluation_protocol": protocol, "headline": {"SQ": sq, **headline},
            "L1": {"chamfer": cd}}


class PairedBootstrapTests(unittest.TestCase):
    def test_task_id_pairing_joint_validity_and_point_estimate_same_subset(self):
        baseline = {"c": score(.7), "a": score(.1), "b": score(.9), "only_a": score(1),
                    "bad": score(float("nan")), "bool": score(True),
                    "failed": {"success": False, "scores": score(.2)}}
        variant = {"a": score(.3), "b": score(None), "c": score(.9), "only_b": score(.8),
                   "bad": score(.4), "bool": score(.4), "failed": score(.4)}
        stats = compare_conditions(baseline, variant, metrics=["SQ"], resamples=500)["metrics"]["SQ"]
        self.assertEqual(stats["paired_task_ids"], ["a", "c"])
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["baseline"], .4)
        self.assertAlmostEqual(stats["variant"], .6)
        self.assertAlmostEqual(stats["delta"], .2)
        np.testing.assert_allclose(stats["ci"], [.2, .2], atol=1e-15)
        self.assertEqual(stats["excluded_tasks"]["b"]["variant"], "metric_missing_or_nonfinite")
        self.assertEqual(stats["excluded_tasks"]["only_b"]["baseline"], "missing_task")
        self.assertEqual(stats["excluded_tasks"]["failed"]["baseline"], "execution_failed")

    def test_cd_difference_of_medians_not_median_of_differences(self):
        a = np.array([0., 10., 11.])
        b = np.array([1., 10., 100.])
        baseline = {str(i): score(.2, v) for i, v in enumerate(a)}
        variant = {str(i): score(.3, v) for i, v in enumerate(b)}
        actual = compare_conditions(baseline, variant, ["chamfer"], resamples=501, seed=17)["metrics"]["chamfer"]
        self.assertEqual(actual["delta"], 0.)
        self.assertNotEqual(actual["delta"], np.median(b - a))
        rng = np.random.default_rng(17)
        diffs = []
        for _ in range(501):
            indices = rng.integers(0, 3, size=3)
            diffs.append(float(np.median(b[indices]) - np.median(a[indices])))
        np.testing.assert_allclose(actual["ci"], np.quantile(diffs, [.025, .975]))

    def test_multi_threshold_part_f1_and_mpart_f1_supported(self):
        a = {
            "t1": score(.2, **{"part_f1@iou0.10": .4, "part_f1@iou0.25": .3,
                               "part_f1@iou0.5": .2, "part_f1@iou0.75": .1, "mPart_F1": .25}),
            "t2": score(.3, **{"part_f1@iou0.10": .6, "part_f1@iou0.25": .4,
                               "part_f1@iou0.5": .2, "part_f1@iou0.75": .0, "mPart_F1": .30}),
        }
        b = {
            "t1": score(.4, **{"part_f1@iou0.10": .5, "part_f1@iou0.25": .4,
                               "part_f1@iou0.5": .3, "part_f1@iou0.75": .2, "mPart_F1": .35}),
            "t2": score(.5, **{"part_f1@iou0.10": .7, "part_f1@iou0.25": .5,
                               "part_f1@iou0.5": .3, "part_f1@iou0.75": .1, "mPart_F1": .40}),
        }
        res = compare_conditions(
            a, b,
            ["part_f1@iou0.10", "part_f1@iou0.25", "part_f1@iou0.5", "part_f1@iou0.75", "mPart_F1"],
            resamples=200,
        )["metrics"]
        for k in ("part_f1@iou0.10", "part_f1@iou0.25", "part_f1@iou0.5", "part_f1@iou0.75", "mPart_F1"):
            self.assertAlmostEqual(res[k]["delta"], 0.1)

        thr_a = {"x": score(.2, part_f1_by_threshold={
            "0.1": {"f1": .4}, "0.25": {"f1": .3}, "0.5": {"f1": .2}, "0.75": {"f1": .1}})}
        thr_b = {"x": score(.4, part_f1_by_threshold={
            "0.1": {"f1": .8}, "0.25": {"f1": .6}, "0.5": {"f1": .4}, "0.75": {"f1": .2}})}
        backfilled = compare_conditions(thr_a, thr_b, ["mPart_F1"], resamples=10)["metrics"]["mPart_F1"]
        self.assertAlmostEqual(backfilled["baseline"], .25)
        self.assertAlmostEqual(backfilled["variant"], .50)

    def test_reproducibility_order_invariance_and_sign_reversal(self):
        a = {str(i): score(i / 20) for i in range(8)}
        b = {str(i): score((i + (-1) ** i * 2) / 20) for i in range(8)}
        r1 = compare_conditions(a, b, ["SQ"], resamples=503, seed=91)
        r2 = compare_conditions(dict(reversed(list(a.items()))), dict(reversed(list(b.items()))),
                                ["SQ"], resamples=503, seed=91)
        self.assertEqual(r1, r2)
        reverse = compare_conditions(b, a, ["SQ"], resamples=503, seed=91)["metrics"]["SQ"]
        np.testing.assert_allclose(reverse["ci"], -np.array(r1["metrics"]["SQ"]["ci"])[::-1])

    def test_metric_validity_gates_and_actual_denominators(self):
        a = {
            "good": score(.1, n_matches=2, B_material=.3, B_material_n_scored=1,
                          delta_auc=.2, expen_mean=.02, contact_f_auc=.7,
                          contact_protocol="contact_v2", contact_valid_for_auc=True, n_gt_edges=5),
            "few": score(.2, n_matches=1, B_material=.8, B_material_n_scored=0,
                         delta_auc=.9, expen_mean=.1, contact_f_auc=.9,
                         contact_valid_for_auc=False, n_gt_edges=4),
        }
        result = compare_conditions(a, a, ["SQ", "B_material", "delta_auc", "expen_mean", "contact_f_auc"], resamples=30)
        self.assertEqual(result["metrics"]["SQ"]["n"], 2)
        for metric in ("B_material", "delta_auc", "expen_mean", "contact_f_auc"):
            self.assertEqual(result["metrics"][metric]["n"], 1)
            self.assertIsNone(result["metrics"][metric]["ci"])
            self.assertEqual(result["metrics"][metric]["resamples_used"], 0)

    def test_explicit_subset_and_missing_requested_tasks(self):
        a = {"a": score(.1), "outside": score(.7)}
        b = {"a": score(.3), "outside": score(.9)}
        result = compare_conditions(a, b, ["SQ"], task_ids=["a", "missing"], resamples=5)
        self.assertEqual(result["n_requested_tasks"], 2)
        self.assertEqual(result["metrics"]["SQ"]["n"], 1)
        self.assertEqual(result["excluded_outside_task_list"]["baseline"], ["outside"])
        self.assertEqual(result["metrics"]["SQ"]["excluded_tasks"]["missing"]["baseline"], "missing_task")

    def test_mixed_protocols_and_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "mixed evaluation"):
            compare_conditions({"a": score(.1, protocol="protocol-a")},
                               {"a": score(.2, protocol="protocol-b")})
        with self.assertRaisesRegex(ValueError, "mixed evaluation"):
            compare_conditions({"a": {"headline": {"SQ": .1}}}, {"a": score(.2)})
        a = {"a": score(.1, contact_f_auc=.2, contact_protocol="contact-a")}
        b = {"a": score(.1, contact_f_auc=.4, contact_protocol="contact_v2")}
        with self.assertRaisesRegex(ValueError, "mixed contact"):
            compare_conditions(a, b, ["contact_f_auc"])
        for invalid in (None, [], 1, ""):
            b["a"]["headline"]["contact_protocol"] = invalid
            with self.assertRaisesRegex(ValueError, "Invalid contact_protocol"):
                compare_conditions(a, b, ["contact_f_auc"])
        with self.assertRaisesRegex(ValueError, "Duplicate task"):
            index_records([{"task_id": "a", **score(.1)}, {"task_id": "a", **score(.2)}])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            index_records({"a": {"task_id": "b", **score(.1)}})
        with self.assertRaisesRegex(ValueError, "success must be a boolean"):
            index_records({"a": {"scores": {"success": "false", **score(.1)}}})

    def test_no_pairs_and_validation(self):
        result = compare_conditions({}, {}, ["SQ"], resamples=10)["metrics"]["SQ"]
        self.assertEqual(result["n"], 0)
        self.assertIsNone(result["delta"])
        self.assertIsNone(result["ci"])
        for kwargs in ({"resamples": 0}, {"seed": -1}, {"confidence": 1.}, {"aggregation": "sum"}):
            with self.assertRaises(ValueError):
                bootstrap_difference([1, 2], [3, 4], **kwargs)
        with self.assertRaises(ValueError):
            bootstrap_difference([1], [1, 2])
        malformed = {"a": {"headline": {"SQ": .1}, "L1": [1]}}
        result = compare_conditions(malformed, malformed, ["chamfer"])["metrics"]["chamfer"]
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["excluded_tasks"]["a"]["baseline"], "metric_missing_or_nonfinite")

    def test_optional_wilcoxon_and_zero_difference_handling(self):
        a = {str(i): score(i / 20) for i in range(10)}
        b = {str(i): score((i + 1) / 20) for i in range(10)}
        result = compare_conditions(a, b, ["SQ"], resamples=50, wilcoxon=True)["metrics"]["SQ"]["wilcoxon"]
        self.assertEqual(result["method"], "approx")
        self.assertEqual(result["zero_method"], "wilcox")
        self.assertEqual(result["n_nonzero"], 10)
        self.assertGreater(result["pvalue"], 0)
        self.assertLess(result["pvalue"], .05)
        zero = compare_conditions(a, a, ["SQ"], resamples=50, wilcoxon=True)["metrics"]["SQ"]["wilcoxon"]
        self.assertEqual(zero["pvalue"], 1)
        self.assertEqual(zero["status"], "all_differences_zero")


class InputAndCLITests(unittest.TestCase):
    def test_cli_roundtrip_provenance_and_default_resample_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.json"
            variant = root / "variant.json"
            output = root / "nested" / "out" / "paired.json"
            baseline.write_text(json.dumps({"b": score(.2), "a": score(.1)}), encoding="utf-8")
            variant.write_text(json.dumps({"a": score(.4), "b": score(.5)}), encoding="utf-8")
            main(["--baseline", str(baseline), "--variant", str(variant), "--output", str(output),
                  "--metrics", "SQ", "--seed", "2"])
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["metrics"]["SQ"]["resamples_used"], 10000)
            self.assertEqual(result["metrics"]["SQ"]["paired_task_ids"], ["a", "b"])
            self.assertAlmostEqual(result["metrics"]["SQ"]["delta"], .3)
            self.assertEqual(len(result["inputs"]["baseline"]["sha256"]), 64)

    def test_directory_track_selection_workspace_skipping_and_protocol_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for task_id in ("ok", "missing_log", "mismatched"):
                run = root / task_id / "A2"
                run.mkdir(parents=True)
                payload = {"task_id": task_id, **score(.2)}
                if task_id == "mismatched":
                    payload["gen_blend_sha256"] = hashlib.sha256(b"bytes-a").hexdigest()
                (run / "scores.json").write_text(json.dumps(payload), encoding="utf-8")
            (root / "ok/A2/run_log.json").write_text(json.dumps({"success": True}), encoding="utf-8")
            (root / "mismatched/A2/run_log.json").write_text(json.dumps({"success": True}), encoding="utf-8")
            (root / "mismatched/A2/output.blend").write_bytes(b"bytes-b")
            (root / "ok/A2/scores.previous-000.json").write_text(
                json.dumps({"task_id": "ok", **score(.99)}), encoding="utf-8")
            # Inner workspace_0 scores.json must be ignored automatically.
            ws = root / "ok/A2/workspace_0"
            ws.mkdir()
            (ws / "scores.json").write_text(json.dumps({"task_id": "ok", **score(.88)}), encoding="utf-8")

            rows, provenance = load_condition(root)
            result = compare_conditions(rows, rows, ["SQ"])["metrics"]["SQ"]
            self.assertEqual(result["paired_task_ids"], ["ok"])
            self.assertEqual(result["excluded_tasks"]["missing_log"]["baseline"], "missing_run_log")
            self.assertEqual(result["excluded_tasks"]["mismatched"]["baseline"], "blend_sha256_mismatch")
            self.assertEqual(len(provenance["files"]), 3)

            # Adding A1 alongside A2 requires --track unless disambiguated.
            a1 = root / "ok/A1"
            a1.mkdir()
            (a1 / "scores.json").write_text(json.dumps({"task_id": "ok", **score(.5)}), encoding="utf-8")
            (a1 / "run_log.json").write_text(json.dumps({"success": True}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--track A1 or --track A2"):
                load_condition(root)
            only_a1, _ = load_condition(root, track="A1")
            self.assertEqual(list(only_a1), ["ok"])
            self.assertEqual(only_a1["ok"]["scores"]["headline"]["SQ"], .5)

            # Non-matching evaluation_protocol in directory mode is rejected.
            (a1 / "scores.json").write_text(
                json.dumps({"task_id": "ok", **score(.5, protocol="protocol-b")}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Protocol mismatch"):
                load_condition(root, track="A1")

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"same": {}, "same": {}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                load_condition(path)

    def test_cli_directory_input_files_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected = []
            for condition in ("baseline", "variant"):
                run = root / condition / "task" / "A2"
                run.mkdir(parents=True)
                scores = run / "scores.json"
                log = run / "run_log.json"
                scores.write_text(json.dumps({"task_id": "task", **score(.2)}), encoding="utf-8")
                log.write_text(json.dumps({"success": True}), encoding="utf-8")
                protected.extend([scores, log])
            ids = root / "ids.txt"
            ids.write_text("# task subset\ntask\n", encoding="utf-8")
            protected.append(ids)
            arguments = ["--baseline", str(root / "baseline"), "--variant", str(root / "variant"),
                         "--track", "A2", "--ids", str(ids), "--metrics", "SQ"]
            for path in protected:
                with self.subTest(output=path.name):
                    original = path.read_bytes()
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                        main(arguments + ["--output", str(path)])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("must not overwrite an input file", stderr.getvalue())
                    self.assertEqual(path.read_bytes(), original)
            report = root / "baseline/task/A2/paired.json"
            main(arguments + ["--output", str(report)])
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["metrics"]["SQ"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
