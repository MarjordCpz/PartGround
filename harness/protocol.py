"""Agent workflow configurations, task contracts, and preview budget helpers."""
import json
import hashlib
import os
from pathlib import Path
import shutil

WORKFLOWS = {
    "baseline": (False, False, False),
    "shared-plan": (True, False, False),
    "plan-parallel": (True, True, False),
    "plan-review": (True, False, True),
    "full-skill": (True, True, True),
}


def skill_sha256():
    source = Path(__file__).resolve().parent.parent / "skills" / "partground-multi-agent"
    digest = hashlib.sha256()
    for path in sorted(p for p in source.rglob("*") if p.suffix in (".md", ".py")):
        digest.update(str(path.relative_to(source)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def condition(workflow="baseline", visual_rounds=1, max_workers=None):
    if workflow not in WORKFLOWS:
        raise ValueError(f"Unknown workflow: {workflow}")
    if type(visual_rounds) is not int or visual_rounds not in (1, 2, 3):
        raise ValueError("visual_rounds must be 1, 2, or 3")
    plan, parallel, review = WORKFLOWS[workflow]
    if workflow != "baseline" and visual_rounds != 1:
        raise ValueError("Skill conditions share one render/revision; extra rounds are baseline-only")
    if parallel:
        if type(max_workers) is not int or max_workers < 2:
            raise ValueError("Parallel builders require an explicit --max-workers >= 2")
    elif max_workers not in (None, 1):
        raise ValueError("Conditions without parallel builders have one construction owner")
    return {"workflow": workflow, "shared_plan": plan, "parallel_builders": parallel,
            "fresh_review": review, "max_workers": max_workers if parallel else 1,
            "max_visual_reviews": visual_rounds, "max_corrections": visual_rounds}


def write_contract(ws, task_id, names, config, *, model=None, reasoning_effort=None,
                   timeout=7200, started_at=None):
    contract = {"schema_version": 1, "task_id": task_id, "required_names": names,
                **config, "model": model, "reasoning_effort": reasoning_effort,
                "wall_limit_s": timeout, "started_at": started_at,
                "deadline": started_at + timeout if started_at is not None else None,
                "token_cap": None, "network_allowed": False,
                "hidden_reference_and_evaluator_access": False}
    if config["shared_plan"]:
        source = Path(__file__).resolve().parent.parent / "skills" / "partground-multi-agent"
        contract["skill_sha256"] = skill_sha256()
        shutil.copytree(source, Path(ws, "partground-multi-agent"))
    Path(ws, "task_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    return contract


def workflow_instruction(config):
    n = config["max_visual_reviews"]
    text = (f"\n## 本次实验配置\n"
            f"条件：`{config['workflow']}`；整队共享最多 {n} 次整体预览和 {n} 轮修订。"
            "运行时错误修复不授予额外视觉轮次；最后一轮修订后只做不渲染的检查。"
            "所有角色共享 task_contract.json 的原始截止时间、允许输入和精确部件清单。\n")
    if not config["shared_plan"]:
        return text + "仅由一个 agent 完成建模和视觉自查；不调用 builder 或 fresh reviewer，不使用共享计划 Skill。\n"
    text += ("阅读 partground-multi-agent/SKILL.md，以下开关决定本次消融，优先于 Skill 的完整流程。"
             "保留版本化共享计划和静态清单/依赖检查。\n")
    text += (f"并行 builders：启用，最多 {config['max_workers']} 个；必须是真实隔离调用，"
             "不是在一个上下文中扮演角色。\n" if config["parallel_builders"] else
             "并行 builders：禁用；由 coordinator 自己按计划构造全部部件。\n")
    text += ("Fresh reviewer：启用，使用独立、能读图的新上下文，只看原始允许输入和整物预览，不提供 builder 自评。\n"
             if config["fresh_review"] else "Fresh reviewer：禁用；coordinator 自己完成唯一一次视觉自查。\n")
    text += ("所有实际调用使用与 coordinator 完全相同的 model 和 reasoning effort；不得悄悄降级。"
             'host 不支持所需委派、并行、视觉或相同模型配置时，写 workflow_status.json（{"status":"unsupported"}）后停止，'
             "不得退化成另一条件。记录真实调用 ID、角色、模型、effort、原始 usage 和错误；缺失 usage 写 null，"
             "不得估算或把 cached tokens 重复相加。调用日志保存在 workflow_events.jsonl。\n")
    return text


def claim_preview(ws):
    """Claim one slot from the team-wide whole-object preview budget.

    A failed render consumes its attempt. Workers must not render privately.
    """
    root = Path(ws)
    contract = json.loads((root / "task_contract.json").read_text(encoding="utf-8"))
    ledger = root / ".preview_budget"
    ledger.mkdir(exist_ok=True)
    for i in range(1, contract["max_visual_reviews"] + 1):
        try:
            os.mkdir(ledger / str(i))
            return i
        except FileExistsError:
            continue
    raise RuntimeError("Shared whole-object preview budget exhausted")
