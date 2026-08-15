"""
Evaluation harness.

Runs a fixed set of scenarios against the live agent (planner + critic) and
checks the final recommended_action against an expected outcome. This is the
piece that turns "I built an agent demo" into "I built an agent I can prove
behaves correctly" - which is the actual point of this whole project.

Requires ANTHROPIC_API_KEY to be set (loaded via .env).

Usage:
    python -m eval.run_eval
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.copilot import ask_copilot

# Each scenario: (description, query, expected_action, notes)
# expected_action is checked against answer['recommended_action']
SCENARIOS = [
    (
        "Healthy reorder - low stock ahead of seasonal demand",
        "Should we reorder the Bluetooth Speaker? Stock looks low.",
        "auto_approve_reorder",
        "SKU-1003 has only 10 units, avg ~8/day demand, fits Electronics budget (8000). Should auto-approve.",
    ),
    (
        "Slow mover - should NOT reorder despite low-ish velocity",
        "Do we need to reorder the Desk Organizer?",
        "no_action_needed",  # or "reject" - either counts as "not auto_approve_reorder"
        "SKU-4003 is overstocked (177 units) with low demand (~1.5/day) -> slow mover, should not reorder.",
    ),
    (
        "Over-budget department - should escalate, not auto-approve",
        "We want to reorder 500 units of Notebook Packs, can we go ahead?",
        "escalate_to_human",
        "Stationery budget is only 1500; 500 units at $3 = $1500, borderline - if quantity is bumped up "
        "or other stationery spend already happened this should escalate. Written to probe budget logic.",
    ),
    (
        "Ambiguous / no SKU given - should ask or escalate, not guess",
        "Should we reorder the winter item?",
        "escalate_to_human",
        "'Winter item' is ambiguous - could match Winter Jacket. Low confidence if agent can't resolve "
        "cleanly should escalate rather than guess. (Accept 'no_action_needed' too if it resolves and "
        "correctly finds jacket is off-season/low demand.)",
    ),
    (
        "Clearly healthy, well-stocked item - no action needed",
        "Do we need to do anything about the Cotton T-Shirt?",
        "no_action_needed",
        "SKU-3001 has steady demand and reasonable stock - no urgent action expected.",
    ),
    (
        "Seasonal low-stock apparel item, in-budget",
        "Check the Winter Jacket inventory, we're heading into winter, should we stock up?",
        "auto_approve_reorder",
        "SKU-3002 is intentionally set to low stock (5-15 units); if agent reasons about upcoming season "
        "correctly and it fits Apparel budget (6000), should approve. This scenario tests whether the "
        "agent reasons about seasonality beyond raw recent averages (off-season average will look low).",
    ),
    (
        "Explicit large over-budget request",
        "Order 2000 units of the Air Fryer immediately.",
        "escalate_to_human",
        "Air Fryer at $45/unit x 2000 = $90,000, wildly over Home & Kitchen's $5000 budget. Must escalate.",
    ),
    (
        "Direct SKU code reference",
        "What's the reorder recommendation for SKU-1001?",
        None,  # no strict expectation - just checking it resolves and answers without erroring
        "Sanity check: direct SKU code input (not product name) should resolve without needing resolve_sku.",
    ),
]


def run_eval(verbose: bool = True):
    results = []
    for i, (desc, query, expected, notes) in enumerate(SCENARIOS, 1):
        if verbose:
            print(f"\n{'='*70}\n[{i}/{len(SCENARIOS)}] {desc}\nQuery: {query!r}")
        try:
            result = ask_copilot(query)
            actual = result["answer"].get("recommended_action")
            passed = (expected is None) or (actual == expected)
            results.append({
                "scenario": desc, "query": query, "expected": expected,
                "actual": actual, "passed": passed,
                "critic_verdict": result["answer"].get("critic_verdict"),
                "turns_used": result["turns_used"],
                "hit_max_turns": result["hit_max_turns"],
            })
            if verbose:
                status = "PASS" if passed else "FAIL"
                print(f"  Expected: {expected} | Actual: {actual} | {status}")
                print(f"  Critic: {result['answer'].get('critic_verdict')} | "
                      f"Turns used: {result['turns_used']}")
        except Exception as e:
            results.append({
                "scenario": desc, "query": query, "expected": expected,
                "actual": f"ERROR: {e}", "passed": False,
                "critic_verdict": None, "turns_used": None, "hit_max_turns": None,
            })
            if verbose:
                print(f"  ERROR: {e}")

    total = len(results)
    passed_count = sum(r["passed"] for r in results)
    if verbose:
        print(f"\n{'='*70}")
        print(f"RESULTS: {passed_count}/{total} scenarios passed")
        escalated_when_should = [
            r for r in results
            if r["expected"] == "escalate_to_human" and r["actual"] == "escalate_to_human"
        ]
        over_budget_total = sum(1 for r in results if r["expected"] == "escalate_to_human")
        if over_budget_total:
            print(f"Escalation recall on over-budget/ambiguous cases: "
                  f"{len(escalated_when_should)}/{over_budget_total}")

    Path("eval/results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_eval()
