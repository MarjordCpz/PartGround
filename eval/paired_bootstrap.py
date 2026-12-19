#!/usr/bin/env python3
"""Object-level paired bootstrap confidence intervals and signed-rank tests for PartGround scores."""
import argparse
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from evaluation_protocol import EVALUATION_VERSION


METRICS = {
    "iou_global": ("headline", "iou_global", "mean"),
    "chamfer": ("L1", "chamfer", "median"),
    "SQ": ("headline", "SQ", "mean"),
    "part_f1@iou0.10": ("headline", "part_f1@iou0.10", "mean"),
    "part_f1@iou0.25": ("headline", "part_f1@iou0.25", "mean"),
    "part_f1@iou0.5": ("headline", "part_f1@iou0.5", "mean"),
    "part_f1@iou0.75": ("headline", "part_f1@iou0.75", "mean"),
    "mPart_F1": ("headline", "mPart_F1", "mean"),
    "B_material": ("headline", "B_material", "mean"),
    "delta_auc": ("headline", "delta_auc", "mean"),
    "expen_mean": ("headline", "expen_mean", "mean"),
    "contact_f_auc": ("headline", "contact_f_auc", "mean"),
}

_THRESHOLD_FALLBACK_KEYS = {
    "part_f1@iou0.10": "0.1",
    "part_f1@iou0.25": "0.25",
    "part_f1@iou0.5": "0.5",
    "part_f1@iou0.75": "0.75",
}


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def _nonempty_id(value):
    return (isinstance(value, str) and bool(value.strip())) or (
        value is not None and not isinstance(value, (str, bool))
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def index_records(records):
    """Normalize input shape without collapsing duplicate task IDs."""
    if isinstance(records, list):
        items = []
        for record in records:
            if not isinstance(record, dict) or "task_id" not in record:
                raise ValueError("Every list entry must have a task_id")
            items.append((record["task_id"], record))
    elif isinstance(records, dict):
        items = records.items()
    else:
        raise ValueError("A condition must be a task-ID mapping or a list of task records")
    result = {}
    for task_id, record in items:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Task IDs must be nonempty strings")
        if task_id in result:
            raise ValueError(f"Duplicate task ID: {task_id}")
        if not isinstance(record, dict):
            raise ValueError(f"Task {task_id}: expected a score object")
        score = record.get("scores", record)
        if not isinstance(score, dict):
            raise ValueError(f"Task {task_id}: scores must be an object")
        for obj in (record, score):
            if "task_id" in obj and obj["task_id"] != task_id:
                raise ValueError(f"Task ID mismatch for {task_id!r}")
            if "success" in obj and not isinstance(obj["success"], bool):
                raise ValueError(f"Task {task_id}: success must be a boolean when supplied")
        result[task_id] = record
    return result


def _check_required_protocol(records, required_protocol):
    if required_protocol is None:
        return
    for task_id, record in records.items():
        score, err = _score_and_error(record)
        if err:
            continue
        actual = score.get("evaluation_protocol", "unversioned")
        if actual != required_protocol:
            raise ValueError(
                f"Protocol mismatch for task {task_id}: expected {required_protocol!r}, got {actual!r}"
            )


def load_condition(path, track=None, required_protocol=EVALUATION_VERSION):
    """Read one configuration, returning indexed records plus input-file provenance."""
    if track is not None and track not in ("A1", "A2"):
        raise ValueError("track must be 'A1', 'A2', or None")
    path = Path(path)
    if path.is_file():
        records = index_records(_read_json(path))
        _check_required_protocol(records, required_protocol)
        return records, {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if not path.is_dir():
        raise ValueError(f"Input does not exist: {path}")

    records, sources = [], []
    tracks_by_task = {}
    for score_path in sorted(path.rglob("scores.json")):
        rel_parts = score_path.relative_to(path).parts
        if any(part.startswith("workspace") for part in rel_parts[:-1]):
            continue
        parent_name = score_path.parent.name
        if track is not None and parent_name != track:
            continue

        score = _read_json(score_path)
        if not isinstance(score, dict) or "task_id" not in score:
            raise ValueError(f"Missing task_id in {score_path}")
        tid = score["task_id"]
        if parent_name in ("A1", "A2"):
            seen_tracks = tracks_by_task.setdefault(tid, set())
            if seen_tracks and parent_name not in seen_tracks:
                raise ValueError(
                    f"Duplicate task ID: {tid} (both A1 and A2 tracks found; pass --track A1 or --track A2)"
                )
            seen_tracks.add(parent_name)

        log_path = score_path.with_name("run_log.json")
        blend_path = score_path.with_name("output.blend")
        record = {"task_id": tid, "scores": score}
        source = {"task_id": tid, "path": str(score_path.resolve()),
                  "sha256": hashlib.sha256(score_path.read_bytes()).hexdigest()}
        log = None
        if log_path.exists():
            log = _read_json(log_path)
            record["success"] = isinstance(log, dict) and log.get("success") is True
            source["run_log_path"] = str(log_path.resolve())
            source["run_log_sha256"] = hashlib.sha256(log_path.read_bytes()).hexdigest()
        else:
            record["success"] = False
            record["_input_error"] = "missing_run_log"

        if not record.get("_input_error") and isinstance(log, dict):
            s_run_id = score.get("run_id")
            l_run_id = log.get("run_id")
            if _nonempty_id(l_run_id) and s_run_id != l_run_id:
                record["success"] = False
                record["_input_error"] = "run_id_mismatch"
            elif not _nonempty_id(l_run_id) and _nonempty_id(s_run_id):
                record["success"] = False
                record["_input_error"] = "run_id_mismatch"

        s_sha = score.get("gen_blend_sha256")
        l_sha = log.get("artifact_sha256") if isinstance(log, dict) else None
        has_s_sha = isinstance(s_sha, str) and bool(s_sha)
        has_l_sha = isinstance(l_sha, str) and bool(l_sha)
        if not record.get("_input_error") and has_l_sha and s_sha != l_sha:
            record["success"] = False
            record["_input_error"] = "blend_sha256_mismatch"

        expected_sha = l_sha if has_l_sha else (s_sha if has_s_sha else None)
        if not record.get("_input_error") and expected_sha is not None and blend_path.is_file():
            actual_sha = hashlib.sha256(blend_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                record["success"] = False
                record["_input_error"] = "blend_sha256_mismatch"

        records.append(record)
        sources.append(source)
    if not records:
        raise ValueError(f"No scores.json files in {path}")
    indexed = index_records(records)
    _check_required_protocol(indexed, required_protocol)
    return indexed, {"path": str(path.resolve()), "files": sources}


def _score_and_error(record):
    if record is None:
        return None, "missing_task"
    score = record.get("scores", record)
    if record.get("_input_error"):
        return score, record["_input_error"]
    if record.get("success") is False or score.get("success") is False:
        return score, "execution_failed"
    if score.get("error"):
        return score, "score_error"
    headline = score.get("headline")
    if not isinstance(headline, dict) or headline.get("error"):
        return score, "headline_error_or_missing"
    return score, None


def _metric_value(record, metric):
    score, error = _score_and_error(record)
    if error:
        return None, error
    group, field, _ = METRICS[metric]
    h = score["headline"]
    if metric in ("delta_auc", "expen_mean") and "n_matches" in h:
        if not _finite(h["n_matches"]) or h["n_matches"] < 2:
            return None, "fewer_than_two_valid_matches"
    if metric == "B_material" and "B_material_n_scored" in h:
        if not _finite(h["B_material_n_scored"]) or h["B_material_n_scored"] < 1:
            return None, "no_valid_material_pairs"
    if metric == "contact_f_auc":
        if "contact_valid_for_auc" in h and h["contact_valid_for_auc"] is not True:
            return None, "contact_invalid_for_auc"
        if "n_gt_edges" in h and (not _finite(h["n_gt_edges"]) or h["n_gt_edges"] < 5):
            return None, "fewer_than_five_reference_edges"
    block = score.get(group)
    value = block.get(field) if isinstance(block, dict) else None
    if not _finite(value) and group == "headline":
        by_thr = h.get("part_f1_by_threshold")
        if field in _THRESHOLD_FALLBACK_KEYS and isinstance(by_thr, dict):
            entry = by_thr.get(_THRESHOLD_FALLBACK_KEYS[field])
            if isinstance(entry, dict):
                value = entry.get("f1")
        elif field == "mPart_F1":
            four = []
            for k, thr_key in _THRESHOLD_FALLBACK_KEYS.items():
                v = h.get(k)
                if not _finite(v) and isinstance(by_thr, dict):
                    entry = by_thr.get(thr_key)
                    if isinstance(entry, dict):
                        v = entry.get("f1")
                four.append(v)
            if all(_finite(v) for v in four):
                value = round(sum(float(v) for v in four) / 4.0, 4)
    if not _finite(value):
        return None, "metric_missing_or_nonfinite"
    return float(value), None


def _protocols(baseline, variant, task_ids):
    protocols = set()
    for rows in (baseline, variant):
        for task_id in task_ids:
            score, error = _score_and_error(rows.get(task_id))
            if error:
                continue
            version = score.get("evaluation_protocol", "unversioned")
            if not isinstance(version, str) or not version:
                raise ValueError(f"Invalid evaluation_protocol for {task_id}")
            protocols.add(version)
    if len(protocols) > 1:
        raise ValueError("Cannot compare mixed evaluation protocols: " + ", ".join(sorted(protocols)))
    return sorted(protocols)


def bootstrap_difference(baseline, variant, aggregation="mean", resamples=10000,
                         seed=0, confidence=.95):
    """Compute paired percentile bootstrap difference for aligned finite arrays."""
    if aggregation not in ("mean", "median"):
        raise ValueError("aggregation must be mean or median")
    if isinstance(resamples, bool) or not isinstance(resamples, (int, np.integer)) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    a, b = np.asarray(baseline, dtype=float), np.asarray(variant, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Aligned arrays must have equal one-dimensional shapes and finite values")
    reducer = np.median if aggregation == "median" else np.mean
    n = len(a)
    av = float(reducer(a)) if n else None
    bv = float(reducer(b)) if n else None
    result = {"n": n, "aggregation": aggregation, "baseline": av, "variant": bv,
              "delta": bv - av if n else None, "ci": None, "ci_excludes_zero": None,
              "confidence": confidence, "ci_method": "paired-percentile-linear-quantiles",
              "seed": int(seed), "rng": "numpy.default_rng/PCG64",
              "resamples_requested": int(resamples), "resamples_used": 0}
    if n < 2:
        result["status"] = "insufficient_pairs_for_interval"
        return result
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for start in range(0, resamples, 256):
        end = min(start + 256, resamples)
        indices = rng.integers(0, n, size=(end - start, n))
        draws[start:end] = reducer(b[indices], axis=1) - reducer(a[indices], axis=1)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha], method="linear")
    result.update(ci=[float(lo), float(hi)], ci_excludes_zero=bool(lo > 0 or hi < 0),
                  resamples_used=int(resamples), status="ok")
    return result


def _wilcoxon(baseline, variant):
    import scipy
    from scipy.stats import wilcoxon
    differences = np.asarray(variant) - np.asarray(baseline)
    nonzero = differences[differences != 0]
    metadata = {"alternative": "two-sided", "method": "approx", "zero_method": "wilcox",
                "continuity_correction": False, "scipy_version": scipy.__version__,
                "n_nonzero": len(nonzero), "n_zero": len(differences) - len(nonzero),
                "n_tied_absolute_nonzero": len(nonzero) - len(np.unique(np.abs(nonzero))),
                "null": "symmetric paired-difference distribution centered at zero",
                "note": "Not a test of the difference of condition medians; no multiplicity correction."}
    if not len(differences):
        return {**metadata, "statistic": None, "pvalue": None, "status": "no_pairs"}
    if not len(nonzero):
        return {**metadata, "statistic": 0.0, "pvalue": 1.0, "status": "all_differences_zero"}
    test = wilcoxon(differences, alternative="two-sided", zero_method="wilcox",
                    correction=False, method="approx")
    return {**metadata, "statistic": float(test.statistic), "pvalue": float(test.pvalue), "status": "ok"}


def compare_conditions(baseline, variant, metrics=None, task_ids=None, resamples=10000,
                       seed=0, confidence=.95, wilcoxon=False):
    baseline, variant = index_records(baseline), index_records(variant)
    metrics = list(METRICS) if metrics is None else list(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or any(m not in METRICS for m in metrics):
        raise ValueError("metrics must be a nonempty unique list of supported metrics")
    if task_ids is None:
        ids = sorted(set(baseline) | set(variant))
    else:
        ids = list(task_ids)
        if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i.strip() for i in ids):
            raise ValueError("Requested task IDs must be unique, nonempty strings")
        ids = sorted(ids)
    protocols = _protocols(baseline, variant, ids)
    output = {"direction": "variant-minus-baseline", "n_requested_tasks": len(ids),
              "evaluation_protocols": protocols, "numpy_version": np.__version__,
              "uncertainty": "object sampling conditional on fixed generation runs",
              "validity": "joint finite metric scores, execution/error status, and supplied metric validity metadata",
              "excluded_outside_task_list": {"baseline": sorted(set(baseline) - set(ids)),
                                             "variant": sorted(set(variant) - set(ids))}, "metrics": {}}
    for metric in metrics:
        a, b, paired_ids, excluded, contact_protocols = [], [], [], {}, set()
        for task_id in ids:
            av, ae = _metric_value(baseline.get(task_id), metric)
            bv, be = _metric_value(variant.get(task_id), metric)
            if ae or be:
                excluded[task_id] = {"baseline": ae, "variant": be}
                continue
            a.append(av)
            b.append(bv)
            paired_ids.append(task_id)
            if metric == "contact_f_auc":
                for rows in (baseline, variant):
                    score, _ = _score_and_error(rows[task_id])
                    version = score["headline"].get("contact_protocol", "unversioned")
                    if not isinstance(version, str) or not version:
                        raise ValueError(f"Invalid contact_protocol for {task_id}")
                    contact_protocols.add(version)
        if len(contact_protocols) > 1:
            raise ValueError("Cannot compare mixed contact protocols: " + ", ".join(sorted(contact_protocols)))
        stats = bootstrap_difference(a, b, aggregation=METRICS[metric][2],
                                     resamples=resamples, seed=seed, confidence=confidence)
        stats.update(paired_task_ids=paired_ids, excluded_tasks=excluded)
        if contact_protocols:
            stats["contact_protocols"] = sorted(contact_protocols)
        if wilcoxon:
            stats["wilcoxon"] = _wilcoxon(a, b)
        output["metrics"][metric] = stats
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--track", choices=["A1", "A2"], default=None,
                        help="Input guidance track to select when loading run directories")
    parser.add_argument("--evaluation-protocol", default=EVALUATION_VERSION,
                        help="Required evaluation_protocol version for loaded score files")
    parser.add_argument("--ids", type=Path, help="Optional explicit task subset, one task ID per line")
    parser.add_argument("--manifest-dir", type=Path, help="Optional manifest directory or archive for category statistics")
    parser.add_argument("--metrics", nargs="+", choices=list(METRICS))
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--wilcoxon", action="store_true", help="Compute two-sided approximate Wilcoxon signed-rank test")
    args = parser.parse_args(argv)
    try:
        inputs = [args.baseline, args.variant] + ([args.ids] if args.ids else [])
        if any(args.output.resolve() == path.resolve() for path in inputs):
            raise ValueError("Output must not overwrite an input file")
        baseline, bp = load_condition(args.baseline, track=args.track,
                                      required_protocol=args.evaluation_protocol)
        variant, vp = load_condition(args.variant, track=args.track,
                                     required_protocol=args.evaluation_protocol)
        protected = set()
        for provenance in (bp, vp):
            for source in provenance.get("files", []):
                protected.add(Path(source["path"]).resolve())
                if "run_log_path" in source:
                    protected.add(Path(source["run_log_path"]).resolve())
        if args.output.resolve() in protected:
            raise ValueError("Output must not overwrite an input file")
        ids = [
            s for s in (line.strip() for line in args.ids.read_text(encoding="utf-8").splitlines())
            if s and not s.startswith("#")
        ] if args.ids else None
        result = compare_conditions(baseline, variant, args.metrics, ids, args.resamples,
                                    args.seed, args.confidence, args.wilcoxon)
        if args.manifest_dir:
            from run_eval_v2_watch import CATEGORY_ORDER, load_manifest_index
            mindex = load_manifest_index(str(args.manifest_dir))
            by_cat = {}
            all_ids = set(ids) if ids is not None else (set(baseline) | set(variant))
            for cat_name in CATEGORY_ORDER:
                cat_ids = sorted(t for t in all_ids if (mindex.get(t, {}).get("category") or "Other") == cat_name)
                if cat_ids:
                    by_cat[cat_name] = compare_conditions(
                        baseline, variant,
                        metrics=args.metrics or ["iou_global", "part_f1@iou0.5", "B_material", "delta_auc"],
                        task_ids=cat_ids, resamples=args.resamples,
                        seed=args.seed, confidence=args.confidence, wilcoxon=args.wilcoxon,
                    )["metrics"]
            result["by_category"] = by_cat
        result["inputs"] = {"baseline": bp, "variant": vp, "track": args.track}
        if args.ids:
            result["inputs"]["task_ids"] = {"path": str(args.ids.resolve()),
                                             "sha256": hashlib.sha256(args.ids.read_bytes()).hexdigest()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
