"""
ERP Copilot - Streamlit demo UI.

Run: streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from agent import memory
from agent.copilot import ask_copilot
from tools.data_store import store

st.set_page_config(page_title="ERP Copilot", page_icon="📦", layout="wide")

st.title("📦 ERP Copilot — Agentic Inventory & Reorder Assistant")
st.caption(
    "An agent that plans multi-step investigations across sales, inventory, and budget data, "
    "then decides whether to auto-approve a reorder or escalate to a human — with a rule-based "
    "critic double-checking every auto-approval."
)

with st.sidebar:
    st.header("Catalog snapshot")
    for sku, p in store.products.items():
        inv = store.get_inventory(sku)
        flag = "⚠️" if inv and inv["current_stock"] < inv["reorder_threshold"] else ""
        st.text(f"{flag} {sku} — {p['name']} ({inv['current_stock']} in stock)")

    st.divider()
    st.header("Department budgets")
    for dept, b in store.budgets.items():
        st.text(f"{dept}: ${b['budget_remaining']:.0f}")

st.subheader("Ask the copilot")
example_queries = [
    "Should we reorder the Bluetooth Speaker?",
    "Do we need to reorder the Desk Organizer?",
    "Order 2000 units of the Air Fryer immediately.",
    "Check the Winter Jacket inventory, should we stock up before winter?",
]
cols = st.columns(len(example_queries))
for col, ex in zip(cols, example_queries):
    if col.button(ex, use_container_width=True):
        st.session_state["query"] = ex

query = st.text_input("Your question", value=st.session_state.get("query", ""), key="query_input")

if st.button("Run agent", type="primary") and query:
    with st.spinner("Agent is planning and calling tools..."):
        try:
            result = ask_copilot(query)
        except Exception as e:
            st.error(f"Agent run failed: {e}")
            st.stop()

    answer = result["answer"]
    action = answer.get("recommended_action", "unknown")

    color = {
        "auto_approve_reorder": "green",
        "no_action_needed": "blue",
        "escalate_to_human": "orange",
        "reject": "red",
    }.get(action, "gray")

    st.markdown(f"### Decision: :{color}[{action}]")
    if answer.get("critic_verdict") == "downgraded":
        st.warning(f"⚠️ Critic downgraded this decision: {'; '.join(answer.get('critic_notes', []))}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence", answer.get("confidence", "-"))
    c2.metric("Suggested qty", answer.get("suggested_quantity", "-"))
    c3.metric("Est. cost", f"${answer.get('estimated_cost', 0):.0f}" if answer.get("estimated_cost") else "-")

    st.markdown("**Reasoning**")
    st.write(answer.get("reasoning", "—"))

    if answer.get("flags"):
        st.markdown("**Flags:** " + ", ".join(answer["flags"]))

    with st.expander(f"🔧 Tool calls made ({len(result['tool_calls_made'])}) — see the agent's investigation"):
        for i, tc in enumerate(result["tool_calls_made"], 1):
            st.markdown(f"**{i}. `{tc['tool']}`**")
            st.json({"input": tc["input"], "output": tc["output"]})

    with st.expander("🧠 Past decisions for this SKU"):
        sku = answer.get("sku")
        if sku:
            history = memory.get_history_for_sku(sku)
            if history:
                st.table(history)
            else:
                st.text("No prior decisions logged for this SKU.")
        else:
            st.text("No SKU resolved for this query.")

st.divider()
with st.expander("📜 Recent decision log (all SKUs)"):
    recent = memory.get_recent_decisions()
    if recent:
        st.table(recent)
    else:
        st.text("No decisions logged yet.")
