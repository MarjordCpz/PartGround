#!/usr/bin/env python3
"""Check planning invariants without reading scenes or hidden evaluation data."""

import argparse
import json
from pathlib import Path


def nonnegative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def validate(contract, plan):
    if not isinstance(contract, dict) or not isinstance(plan, dict):
        raise ValueError("contract and plan must be JSON objects")
    task_id = contract.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip() or plan.get("task_id") != task_id:
        raise ValueError("plan must name the contracted task")
    if not isinstance(plan.get("revision"), str) or not plan["revision"].strip():
        raise ValueError("plan requires a nonempty revision")
    names = contract.get("required_names")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("required_names must be a nonempty list of exact part names")
    if len(set(names)) != len(names):
        raise ValueError("task contract contains duplicate part names")
    for field, cap in [("max_workers", "max_workers"), ("visual_reviews", "max_visual_reviews"), ("corrections", "max_corrections")]:
        limit = nonnegative_int(contract.get(cap), cap)
        requested = nonnegative_int(plan.get(field), field)
        if requested > limit:
            raise ValueError(f"plan {field} exceeds task limit {limit}")
    if plan["max_workers"] == 0:
        raise ValueError("a delegated build needs at least one worker slot")
    parts = plan.get("parts")
    if not isinstance(parts, list):
        raise ValueError("parts must be a list")
    found = {}
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("each part must be an object")
        name, owner = part.get("name"), part.get("owner")
        if not isinstance(name, str) or name not in names:
            raise ValueError(f"unexpected part name: {name!r}")
        if name in found:
            raise ValueError(f"duplicate ownership for {name!r}")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError(f"missing owner for {name!r}")
        deps = part.get("depends_on")
        if not isinstance(deps, list) or any(not isinstance(d, str) or d not in names for d in deps):
            raise ValueError(f"invalid dependencies for {name!r}")
        if len(set(deps)) != len(deps):
            raise ValueError(f"duplicate dependency for {name!r}")
        found[name] = deps
    missing = set(names) - set(found)
    if missing:
        raise ValueError(f"missing required parts: {sorted(missing)!r}")
    if contract.get("parallel_builders") is False and len({p["owner"] for p in parts}) > 1:
        raise ValueError("parallel_builders is disabled; all parts must share one owner")
    # Kahn traversal detects self-dependencies and cycles without recursion limits.
    remaining = {name: set(deps) for name, deps in found.items()}
    order = []
    while remaining:
        ready = sorted(name for name, deps in remaining.items() if not deps)
        if not ready:
            raise ValueError(f"cyclic dependencies among {sorted(remaining)!r}")
        order.extend(ready)
        for name in ready:
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    try:
        order = validate(
            json.loads(args.contract.read_text(encoding="utf-8")),
            json.loads(args.plan.read_text(encoding="utf-8")),
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"INVALID: {exc}\n")
    print(json.dumps({"valid": True, "dependency_order": order}, ensure_ascii=False))


if __name__ == "__main__":
    main()
