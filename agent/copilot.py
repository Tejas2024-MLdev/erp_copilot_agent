"""
ERP Copilot - top-level entry point.

Wires together: planner (LLM + tools) -> critic (rule-based safety check) -> memory (SQLite log)

Usage:
    from agent.copilot import ask_copilot
    result = ask_copilot("Should we reorder the Bluetooth Speaker?")
"""

from dotenv import load_dotenv

from agent import critic, memory
from agent.planner_gemini import run_agent

load_dotenv()


def ask_copilot(user_query: str, api_key: str | None = None, verbose: bool = False) -> dict:
    run_result = run_agent(user_query, api_key=api_key, verbose=verbose)

    final = critic.review(run_result.final_answer)

    memory.log_decision(user_query, final)

    return {
        "query": user_query,
        "answer": final,
        "tool_calls_made": run_result.tool_calls_made,
        "turns_used": run_result.turns_used,
        "hit_max_turns": run_result.hit_max_turns,
    }


if __name__ == "__main__":
    import json
    import sys

    query = " ".join(sys.argv[1:]) or "Should we reorder the Bluetooth Speaker?"
    result = ask_copilot(query, verbose=True)
    print(json.dumps(result, indent=2, default=str))
