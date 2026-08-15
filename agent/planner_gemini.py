"""
Gemini version of the hand-rolled planner/executor loop.

Same design as agent/planner.py (Anthropic version): explicit loop, not a
framework's black-box agent executor. Function calling is done manually
(automatic_function_calling disabled) so every tool call and result is
visible and logged, exactly like the Anthropic version.

Swap-in replacement: agent/copilot.py can import from either planner.py or
planner_gemini.py - same run_agent() signature and AgentRunResult shape.
"""

import json
import os
import re
import time
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import ClientError
from pydantic import BaseModel

from tools.erp_tools import TOOL_REGISTRY

MODEL = "gemini-3.1-flash-lite"  # free-tier available; most generous RPM among current models
MAX_TURNS = 8
MAX_RETRIES = 4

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


def _build_tool_declarations():
    """Convert TOOL_REGISTRY pydantic schemas into Gemini FunctionDeclaration format."""
    declarations = []
    for name, (fn, input_model) in TOOL_REGISTRY.items():
        schema = input_model.model_json_schema()
        schema.pop("title", None)
        # Gemini's schema validator is stricter about extra JSON Schema keys
        # pydantic sometimes emits (e.g. "$defs") - strip anything not needed.
        schema.pop("$defs", None)
        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=(fn.__doc__ or "").strip(),
                parameters=schema,
            )
        )
    return declarations


TOOL_DECLARATIONS = _build_tool_declarations()
GEMINI_TOOL = types.Tool(function_declarations=TOOL_DECLARATIONS)


def _execute_tool(name: str, tool_input: dict) -> dict:
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool: {name}"}
    fn, input_model = TOOL_REGISTRY[name]
    try:
        parsed = input_model(**tool_input)
    except Exception as e:
        return {"error": f"Invalid input for {name}: {e}"}
    try:
        return fn(parsed)
    except Exception as e:
        return {"error": f"Tool {name} raised an exception: {e}"}


class AgentRunResult(BaseModel):
    final_answer: dict
    transcript: list
    tool_calls_made: list
    turns_used: int
    hit_max_turns: bool = False


def _generate_with_retry(client, model, contents, config, verbose=False):
    """Wraps generate_content with retry/backoff on 429 rate-limit errors.
    Free-tier quotas are low enough that a single eval run can hit them -
    this makes that a brief pause instead of a crashed run."""
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except ClientError as e:
            last_err = e
            if getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e):
                # try to pull the suggested retry delay out of the error message,
                # but floor it at 20s - Google's suggested delay is sometimes far
                # shorter than the actual RPM window reset
                match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", str(e))
                suggested = int(match.group(1)) if match else 0
                wait_s = max(suggested + 2, 20) if attempt == 0 else max((2 ** attempt) * 15, 20)
                if verbose:
                    print(f"[rate limited] retrying in {wait_s}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait_s)
                continue
            raise
    raise last_err


def run_agent(user_query: str, api_key: str | None = None, verbose: bool = False) -> AgentRunResult:
    client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY"))

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[GEMINI_TOOL],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_query)])]
    transcript = [{"role": "user", "content": user_query}]
    tool_calls_made = []

    for turn in range(MAX_TURNS):
        if turn > 0:
            time.sleep(4)  # space out calls within a single agent run to respect free-tier RPM
        response = _generate_with_retry(client, MODEL, contents, config, verbose=verbose)

        candidate_content = response.candidates[0].content
        contents.append(candidate_content)

        function_calls = response.function_calls or []

        if function_calls:
            transcript.append({
                "role": "assistant",
                "content": [{"type": "tool_use", "name": fc.name, "input": dict(fc.args)} for fc in function_calls],
            })

            response_parts = []
            for fc in function_calls:
                args = dict(fc.args)
                if verbose:
                    print(f"[turn {turn}] calling {fc.name}({args})")
                result = _execute_tool(fc.name, args)
                tool_calls_made.append({"tool": fc.name, "input": args, "output": result})
                response_parts.append(
                    types.Part.from_function_response(name=fc.name, response=result)
                )

            tool_result_content = types.Content(role="tool", parts=response_parts)
            contents.append(tool_result_content)
            transcript.append({
                "role": "tool",
                "content": [{"tool": fc.name} for fc in function_calls],
            })
            continue

        # No function calls - expect the final JSON answer as text
        text = response.text or ""
        transcript.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        final = _parse_json_answer(text)
        return AgentRunResult(
            final_answer=final,
            transcript=transcript,
            tool_calls_made=tool_calls_made,
            turns_used=turn + 1,
            hit_max_turns=False,
        )

    return AgentRunResult(
        final_answer={"error": "max_turns_exceeded", "recommended_action": "escalate_to_human",
                      "reasoning": "Agent could not reach a conclusion within the turn budget."},
        transcript=transcript,
        tool_calls_made=tool_calls_made,
        turns_used=MAX_TURNS,
        hit_max_turns=True,
    )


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