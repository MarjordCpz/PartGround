#!/usr/bin/env python3
"""题目集分层比例抽样：按部件数量档位（T1/T2/T3）与 12 个高层类别做分层比例抽样，
默认生成 200 题候选提案（T1 30 / T2 120 / T3 50，组内按部件数等距抽样覆盖不同结构规模；
经后续质量检查筛选后确定为 benchmark_data/agent_subset_ids.txt 的 185 题智能体子集）。
用法: python3 select_taskset.py [--t1 30] [--t2 120] [--t3 50] [--max-parts 100] [--out data/audit/taskset_proposal.json]
"""
import argparse
import collections
import os
import re

import common as C

GROUPS = {
    "载具": [
        "car", "luxury-supercar", "racing", "bicycle", "aircraft", "helicopter", "drone",
        "bus", "buggy", "cargo", "vehicle", "industrial-vehicle", "historic-vehicle",
        "hovercraft", "naval", "historic-watercraft", "fire-department", "motorcycle",
        "scooter", "train", "tram", "air-baloon", "spaceship", "boat", "truck", "van",
        "ambulance", "tractor",
    ],
    "家具": [
        "chair", "bar-chair", "bed", "bedroom", "bench", "bookcase", "cabinets", "commode",
        "desk", "furniture", "wardrobe", "table", "sofa", "stool", "nightstand", "dresser",
        "shelving", "office-chair", "kidsfurniture-bed", "kidsfurniture-chair",
        "kidsfurniture-wardrobe", "bathroomfurniture-furniture-set",
        "bathroomfurniture-faucet",
    ],
    "电子电器": [
        "computer", "laptop", "monitor", "keyboard", "mouse", "phone", "celullar-phone",
        "corded-phone", "tablet", "audio", "devices", "game-console", "communication",
        "household-appliances", "kitchen-appliance", "machine", "equipment", "camera",
        "photography", "tv", "projector", "printer", "server",
    ],
    "动物生物": [
        "animal-nature", "mammal", "bird", "fish", "insect", "dinosaur", "reptile",
        "monster-creature", "nature", "microbiology", "internal-organ", "limbs",
        "skeleton", "skull",
    ],
    "人形角色": [
        "character", "man", "woman", "child", "full-body", "head", "humanoids-military",
        "sci-fi-character", "fantasy", "figure", "rigged",
    ],
    "建筑构件": [
        "architecture", "building", "house", "facade-element", "door", "window", "stairs",
        "fence", "landmark", "cityspace", "exterior", "industrial-exterior", "construction",
        "3d-panel", "molding-carving", "column", "roof", "wall",
    ],
    "灯具照明": [
        "lighting", "light", "table-lamps", "floor-lamp", "ceiling-light", "ies-light",
        "industrial-light", "lamp", "lantern",
    ],
    "家居用品": [
        "kitchen", "bathroom", "bathhub", "decoration", "curtain", "carpet",
        "floor-covering", "mirror", "clock", "vase", "bouquet", "plant", "pot",
        "tableware", "drink", "food", "food-drink", "container", "bag-case",
        "accessories", "clothing-accessories", "footwear", "headwear", "man-clothing",
        "bedding", "towel", "fitowall",
    ],
    "工具器械": [
        "handtools", "powertools", "tools", "tool", "instruments", "medical", "medicine",
        "exercise", "machine-tool",
    ],
    "武器军事": [
        "weapon", "military", "historic-military", "military-sci-fi", "historic",
        "historical", "sword", "gun", "rifle", "pistol", "armor",
    ],
    "户外景观": [
        "landscape-nature", "nature-grass", "nature-indoor", "nature-outdoor", "fountain",
        "playground", "outdoor-furniture", "garden", "tree", "ground", "music", "piano",
        "guitar", "drum", "violin",
    ],
}


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


_BOUNDARY_PATTERNS = []
for _group, _kws in GROUPS.items():
    for _kw in _kws:
        _BOUNDARY_PATTERNS.append((
            len(_kw),
            re.compile(r"(?:^|[^a-z0-9])" + re.escape(_kw) + r"(?:$|[^a-z0-9])"),
            _group,
        ))
        _s = _stem(_kw)
        if _s != _kw:
            _BOUNDARY_PATTERNS.append((
                len(_s),
                re.compile(r"(?:^|[^a-z0-9])" + re.escape(_s) + r"(?:$|[^a-z0-9])"),
                _group,
            ))
_BOUNDARY_PATTERNS.sort(key=lambda item: -item[0])


def group_of(cat):
    c = (cat or "").strip().lower()
    if not c:
        return "其他"
    # 第一轮：先遍历全部类别组做精确匹配，避免短前缀词跨组遮蔽精确类别名
    for g, kws in GROUPS.items():
        if c in kws:
            return g
    # 第二轮：单复数同干精确匹配，再按长关键词优先做词边界匹配
    c_stem = _stem(c)
    for g, kws in GROUPS.items():
        for k in kws:
            if c_stem == _stem(k):
                return g
    for _, pat, g in _BOUNDARY_PATTERNS:
        if pat.search(c):
            return g
    return "其他"


def tier_of(n):
    if 2 <= n <= 15:
        return "T1"
    if 16 <= n <= 50:
        return "T2"
    if 51 <= n <= 100:
        return "T3"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", type=int, default=30)
    ap.add_argument("--t2", type=int, default=120)
    ap.add_argument("--t3", type=int, default=50)
    ap.add_argument("--max-parts", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(C.ROOT, "data", "audit", "taskset_proposal.json"))
    args = ap.parse_args()

    pool = {
        "T1": collections.defaultdict(list),
        "T2": collections.defaultdict(list),
        "T3": collections.defaultdict(list),
    }
    for d in sorted(os.listdir(C.TASKS_DIR)):
        m = C.load_json(os.path.join(C.TASKS_DIR, d, "meta.json"), {})
        n = m.get("n_parts") or 0
        if m.get("excluded") or n < 2:
            continue
        t = tier_of(n)
        if t is None or n > args.max_parts:
            continue
        pool[t][group_of(m.get("cat"))].append({
            "id": m["id"],
            "name": m.get("name"),
            "cat": m.get("cat"),
            "n_parts": n,
        })

    quotas = {"T1": args.t1, "T2": args.t2, "T3": args.t3}
    chosen, summary = [], {}
    for t, quota in quotas.items():
        groups = pool[t]
        total = sum(len(v) for v in groups.values())
        if total == 0:
            summary[t] = {"quota": quota, "picked": 0, "by_group": {}}
            continue
        alloc = {}
        for g, items in groups.items():
            alloc[g] = min(len(items), max(1, round(quota * len(items) / total)))
        diff = quota - sum(alloc.values())
        for g in sorted(alloc, key=lambda x: -len(groups[x])):
            if diff == 0:
                break
            step = 1 if diff > 0 else -1
            while diff != 0 and 1 <= alloc[g] + step <= len(groups[g]):
                alloc[g] += step
                diff -= step
        for g, k in alloc.items():
            items = sorted(groups[g], key=lambda x: x["n_parts"])
            if k >= len(items):
                picks = items
            else:
                idx = [round(i * (len(items) - 1) / max(k - 1, 1)) for i in range(k)]
                picks = [items[i] for i in sorted(set(idx))]
            for p in picks:
                p["tier"] = t
                p["group"] = g
            chosen.extend(picks)
        summary[t] = {"quota": quota, "picked": sum(alloc.values()), "by_group": alloc}

    C.save_json({"tasks": chosen, "summary": summary}, args.out)
    C.log(f"select_taskset: {len(chosen)} 题 -> {args.out}")
    for t, s in summary.items():
        C.log(f"  {t}: {s['picked']}/{s['quota']}  分组: {s['by_group']}")


if __name__ == "__main__":
    main()
