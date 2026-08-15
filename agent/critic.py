"""
Critic: a deterministic rule-checker that runs AFTER the LLM planner produces
its final answer, and BEFORE anything is shown to the user as "auto-approved".

This is intentionally NOT another LLM call for the core safety checks - budget
and slow-mover rules are hard business constraints, and enforcing them in code
(rather than hoping the LLM followed the system prompt) is what makes the
"auto-approve vs escalate" boundary trustworthy.

The critic can only make things SAFER (downgrade auto_approve -> escalate),
never override an escalation back to auto-approve.
"""

from tools.erp_tools import (
    BudgetCheckInput, ReorderSuggestionInput, SlowMoverCheckInput,
    check_budget, check_slow_mover, compute_reorder_suggestion,
)


def review(planner_answer: dict) -> dict:
    """
    Returns a copy of planner_answer with:
      - 'critic_verdict': 'confirmed' | 'downgraded' | 'unchanged'
      - 'critic_notes': list[str] explaining any changes
    """
    answer = dict(planner_answer)
    notes = []
    action = answer.get("recommended_action")
    sku = answer.get("sku")

    if action != "auto_approve_reorder":
        answer["critic_verdict"] = "unchanged"
        answer["critic_notes"] = ["No auto-approval claimed; critic checks not required."]
        return answer

    if not sku:
        return _downgrade(answer, "auto_approve_reorder given with no SKU specified.")

    # Hard check 1: re-verify slow-mover status independently
    slow = check_slow_mover(SlowMoverCheckInput(sku=sku))
    if slow.get("is_slow_mover"):
        return _downgrade(
            answer,
            f"Independent slow-mover check flagged {sku} "
            f"({slow.get('days_of_stock_on_hand')} days of stock on hand) - reorder blocked."
        )

    # Hard check 2: re-verify budget independently using the agent's own suggested cost
    cost = answer.get("estimated_cost")
    reorder = compute_reorder_suggestion(ReorderSuggestionInput(sku=sku))
    dept = reorder.get("sku") and _department_for(sku)
    if cost is not None and dept:
        budget = check_budget(BudgetCheckInput(department=dept, amount=cost))
        if not budget.get("fits_within_budget", True):
            return _downgrade(
                answer,
                f"Independent budget check failed for {dept}: "
                f"requested {cost}, remaining {budget.get('budget_remaining')} "
                f"(shortfall {budget.get('shortfall')})."
            )

    # Hard check 3: sanity-check quantity isn't wildly different from the tool's own suggestion
    suggested_qty = answer.get("suggested_quantity")
    tool_qty = reorder.get("suggested_reorder_qty")
    if suggested_qty is not None and tool_qty is not None and tool_qty > 0:
        deviation = abs(suggested_qty - tool_qty) / tool_qty
        if deviation > 0.5:
            return _downgrade(
                answer,
                f"Agent's suggested quantity ({suggested_qty}) deviates >50% from "
                f"tool-computed suggestion ({tool_qty}) - needs human sanity check."
            )

    answer["critic_verdict"] = "confirmed"
    answer["critic_notes"] = ["Passed independent slow-mover, budget, and quantity sanity checks."]
    return answer


def _downgrade(answer: dict, reason: str) -> dict:
    answer["recommended_action"] = "escalate_to_human"
    answer["critic_verdict"] = "downgraded"
    answer["critic_notes"] = [reason]
    answer.setdefault("flags", [])
    if "critic_downgrade" not in answer["flags"]:
        answer["flags"].append("critic_downgrade")
    return answer


def _department_for(sku: str):
    from tools.data_store import store
    p = store.get_product(sku)
    return p["department"] if p else None
