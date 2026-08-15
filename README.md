# ERP Copilot

An agentic system for inventory/reorder decisions. It plans a multi-step
investigation across sales history, stock levels, and budget data, then
decides whether to auto-approve a reorder, escalate it to a human, or flag
that no action is needed. A rule-based critic double-checks anything the
planner tries to auto-approve before it's trusted.

Built this to go with an LLM reporting layer and an order-suggestion engine
I shipped at EAZY ERP — same domain, but with an actual agent loop on top
instead of a single-shot suggestion.

## Architecture

```
                     ┌─────────────────────┐
   User query   ───► │   Planner (LLM)      │
                     │  loop: propose tool → │
                     │  execute → feed back → │
                     │  repeat until done      │
                     └──────────┬───────────┘
                                │
                    ┌───────────┼────────────────────┐
                    ▼           ▼                    ▼
             resolve_sku  get_sales_history   get_inventory_status
             check_slow_mover   compute_reorder_suggestion
             check_budget       draft_purchase_order
                    │
                    ▼
          Draft answer (action, qty, cost, confidence, reasoning)
                    │
                    ▼
        ┌───────────────────────────┐
        │   Critic (deterministic)   │
        │  re-checks slow-mover,       │
        │  budget, quantity sanity      │
        │  independently of the LLM      │
        └────────────┬───────────────┘
                     ▼
        ┌────────────────────────┐
        │  Memory (SQLite log)     │
        └────────────────────────┘
                     ▼
              Final answer
```

The planner loop is hand-rolled (no LangChain/LangGraph agent executor) —
every tool call, result, and retry is explicit in `agent/planner_gemini.py`.
Wanted to actually understand the loop rather than trust a framework's
black box. A LangGraph version comparing the two approaches is planned next.

The critic runs as plain code, not a second LLM call. Budget limits and
slow-mover status are hard constraints with one right answer — they don't
need judgment, they need arithmetic. It can only downgrade an auto-approval
to an escalation, never the reverse: a false escalation costs a few minutes
of human review, a false auto-approval costs money.

## Project structure

```
erp-copilot/
├── data/               synthetic ERP data (products, sales, inventory, budgets)
├── tools/              agent tool functions + pydantic schemas
├── agent/
│   ├── planner.py         Claude version of the planner loop
│   ├── planner_gemini.py  Gemini version (currently used by copilot.py)
│   ├── critic.py          rule-based safety checks
│   ├── memory.py          SQLite decision log
│   └── copilot.py         wires planner -> critic -> memory
├── eval/
│   ├── run_eval.py         8 scenario tests against the live agent
│   └── debug_transcript.py inspects full tool-call traces for a given query
└── app/streamlit_app.py   demo UI
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # add your GEMINI_API_KEY (free at aistudio.google.com)
```

Run:
```bash
python -m agent.copilot "Should we reorder the Bluetooth Speaker?"
streamlit run app/streamlit_app.py
python -m eval.run_eval
```

Note on the free tier: newer Gemini models get a very tight rate limit (5
req/min at one point), and some models get deprecated for new API keys
without warning. Currently on `gemini-3.1-flash-lite` with retry/backoff
built into the planner for 429s — check `MODEL` in `planner_gemini.py` if
Google changes availability again.

## Results

Ran the 8-scenario eval against the live agent: **5/8 passed.**

| # | Scenario | What happened |
|---|---|---|
| 4 | Ambiguous reference ("the winter item") | Scored as failed, but the agent's answer looks correct on inspection — the eval only checks one hardcoded expected value and doesn't allow for an equally valid alternative. Eval bug, not agent bug. |
| 5 | Well-stocked item, expected no action | Agent recommended reordering anyway. `compute_reorder_suggestion` always tops up to a target level — it has no "stock is already fine" floor. The agent just followed the tool. |
| 6 | Seasonal item, reorder expected ahead of season | Agent said no action needed. `get_sales_history` only looks at the last 30 days, which is off-season for this item — the tool has no seasonality awareness, so the agent under-forecasted demand it wasn't shown. |

Failures 5 and 6 are the same root problem from two angles: the reorder tool
only reasons from recent history, with no sense of "is current stock actually
adequate" or "is demand about to shift seasonally."

## Known limitations / next steps

- Reorder tool needs a seasonality signal — compare against the same period
  last year instead of a flat 30-day trailing average.
- Needs a "stock is adequate, don't suggest anything" floor.
- Eval harness should accept multiple valid outcomes per scenario, not one.
- Want to build a LangGraph version of the same agent to compare against the
  hand-rolled loop directly.
- No real ERP connection — data is synthetic (seasonal patterns, weekday
  effects, a couple of intentionally under/over-stocked SKUs are baked into
  `data/generate_data.py`, not random noise).