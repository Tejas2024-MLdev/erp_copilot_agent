"""
Hand-rolled planner/executor loop.

Deliberately NOT using a framework's black-box AgentExecutor - this loop is
written explicitly so it's clear exactly what happens on every turn:
  1. Send conversation + tool definitions to the LLM
  2. If the LLM requests a tool call, execute it locally and feed the result back
  3. Repeat until the LLM produces a final structured answer or we hit max_turns
  4. Hand the final answer to the critic (see critic.py) before returning to the caller

This keeps the "planning" logic inspectable and testable, rather than hidden
inside a library.
"""

import json
import os
from typing import Any

from anthropic import Anthropic
from pydantic import BaseModel

from tools.erp_tools import TOOL_REGISTRY

MODEL = "claude-sonnet-4-6"
MAX_TURNS = 8

SYSTEM_PROMPT = """You are an ERP Copilot agent for a mid-size retail company.
You help with inventory and reordering decisions by using the tools available to you.

Your job for each user request:
1. Figure out which SKU(s) are involved (use resolve_sku if the user gave a product name, not a SKU code).
2. Gather the information you need: sales history, inventory status, slow-mover status,
   reorder suggestion, and budget check - call tools for whichever of these are relevant.
3. Once you have enough information, STOP calling tools and respond with a final answer
   as a JSON object (and nothing else) with this exact shape:

{
  "sku": "<sku or null>",
  "recommended_action": "auto_approve_reorder" | "escalate_to_human" | "no_action_needed" | "reject",
  "suggested_quantity": <int or null>,
  "estimated_cost": <number or null>,
  "confidence": "high" | "medium" | "low",
  "reasoning": "<short explanation citing the specific numbers you found>",
  "flags": ["<any concerns, e.g. 'slow_mover', 'over_budget', 'low_confidence_demand_signal'>"]
}

Rules for deciding recommended_action:
- If the SKU is a slow-mover, do NOT recommend reordering. Use "no_action_needed" or "reject".
- If the reorder cost does not fit within the department's remaining budget, use "escalate_to_human" - never auto-approve something over budget.
- If sales data is sparse/inconsistent (e.g. very low avg_daily_units with high variance) treat confidence as "low" and escalate rather than guessing.
- Only use "auto_approve_reorder" when: not a slow mover, fits budget, and confidence is "medium" or "high".
- Always call check_budget before recommending auto_approve_reorder for anything with a real cost.

Do not include any text outside the JSON object in your final answer.
"""


def _build_tool_schemas():
    """Convert the TOOL_REGISTRY pydantic schemas into Anthropic tool-use format."""
    schemas = []
    for name, (fn, input_model) in TOOL_REGISTRY.items():
        schema = input_model.model_json_schema()
        schema.pop("title", None)
        schemas.append({
            "name": name,
            "description": (fn.__doc__ or "").strip(),
            "input_schema": schema,
        })
    return schemas


TOOL_SCHEMAS = _build_tool_schemas()


def _execute_tool(name: str, tool_input: dict) -> dict:
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool: {name}"}
    fn, input_model = TOOL_REGISTRY[name]
    try:
        parsed = input_model(**tool_input)
    except Exception as e:
        return {"error": f"Invalid input for {name}: {e}"}
    try:
        result = fn(parsed)
        return result
    except Exception as e:
        return {"error": f"Tool {name} raised an exception: {e}"}


class AgentRunResult(BaseModel):
    final_answer: dict
    transcript: list        # full turn-by-turn trace, for the eval harness / UI
    tool_calls_made: list   # flat list of {tool, input, output} for display
    turns_used: int
    hit_max_turns: bool = False


def run_agent(user_query: str, api_key: str | None = None, verbose: bool = False) -> AgentRunResult:
    client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    messages = [{"role": "user", "content": user_query}]
    transcript = [{"role": "user", "content": user_query}]
    tool_calls_made = []

    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        assistant_content = response.content
        messages.append({"role": "assistant", "content": assistant_content})
        transcript.append({"role": "assistant", "content": [_block_to_dict(b) for b in assistant_content]})

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in assistant_content:
                if block.type == "tool_use":
                    if verbose:
                        print(f"[turn {turn}] calling {block.name}({block.input})")
                    result = _execute_tool(block.name, block.input)
                    tool_calls_made.append({"tool": block.name, "input": block.input, "output": result})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })
            messages.append({"role": "user", "content": tool_results})
            transcript.append({"role": "user", "content": tool_results})
            continue

        # No more tool calls - expect a final JSON answer
        text = "".join(b.text for b in assistant_content if b.type == "text")
        final = _parse_json_answer(text)
        return AgentRunResult(
            final_answer=final,
            transcript=transcript,
            tool_calls_made=tool_calls_made,
            turns_used=turn + 1,
            hit_max_turns=False,
        )

    # Exceeded max turns without a final answer
    return AgentRunResult(
        final_answer={"error": "max_turns_exceeded", "recommended_action": "escalate_to_human",
                      "reasoning": "Agent could not reach a conclusion within the turn budget."},
        transcript=transcript,
        tool_calls_made=tool_calls_made,
        turns_used=MAX_TURNS,
        hit_max_turns=True,
    )


def _block_to_dict(block) -> dict:
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "name": block.name, "input": block.input, "id": block.id}
    return {"type": block.type}


def _parse_json_answer(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "failed_to_parse_final_answer", "raw_text": text,
                "recommended_action": "escalate_to_human"}
