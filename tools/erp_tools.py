"""
ERP agent tools.

Each tool is a plain, testable Python function with a strict pydantic schema
for its arguments. These are the functions exposed to the LLM planner as
"function calling" tools - keeping them here (rather than inline prompts)
means they can be unit tested independently of the LLM.
"""

import statistics
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from tools.data_store import store


# ---------- Schemas ----------

class SkuLookupInput(BaseModel):
    query: str = Field(..., description="Product name or SKU code to resolve, e.g. 'jacket' or 'SKU-3002'")

class SalesHistoryInput(BaseModel):
    sku: str
    days: int = Field(30, description="How many days of history to pull")

class InventoryStatusInput(BaseModel):
    sku: str

class SlowMoverCheckInput(BaseModel):
    sku: str

class ReorderSuggestionInput(BaseModel):
    sku: str

class BudgetCheckInput(BaseModel):
    department: str
    amount: float

class DraftPOInput(BaseModel):
    sku: str
    quantity: int


# ---------- Tools ----------

def resolve_sku(input: SkuLookupInput) -> dict:
    """Resolve a free-text product reference to a concrete SKU."""
    q = input.query.strip()
    if q.upper() in store.products:
        return {"matches": [store.get_product(q.upper())]}
    matches = store.find_sku_by_name(q)
    return {"matches": matches}


def get_sales_history(input: SalesHistoryInput) -> dict:
    """Return recent daily sales for a SKU plus summary stats."""
    window = store.get_sales_window(input.sku, input.days)
    if not window:
        return {"error": f"No sales history found for {input.sku}"}
    units = [u for _, u in window]
    return {
        "sku": input.sku,
        "days": input.days,
        "total_units": sum(units),
        "avg_daily_units": round(statistics.mean(units), 2),
        "max_daily_units": max(units),
        "trend_last_7_vs_prior_7": _trend_last_vs_prior(window),
    }


def _trend_last_vs_prior(window):
    if len(window) < 14:
        return None
    last7 = sum(u for _, u in window[-7:])
    prior7 = sum(u for _, u in window[-14:-7])
    if prior7 == 0:
        return None
    return round((last7 - prior7) / prior7 * 100, 1)


def get_inventory_status(input: InventoryStatusInput) -> dict:
    """Return current stock, reorder threshold and lead time for a SKU."""
    inv = store.get_inventory(input.sku)
    if not inv:
        return {"error": f"No inventory record for {input.sku}"}
    return {
        "sku": input.sku,
        **inv,
        "below_reorder_threshold": inv["current_stock"] < inv["reorder_threshold"],
    }


def check_slow_mover(input: SlowMoverCheckInput) -> dict:
    """
    Flag whether a SKU is a slow-mover / at risk of tied-up capital.
    Mirrors the stock-clearance logic: compares current stock against
    recent sales velocity to estimate days-of-stock-on-hand.
    """
    sales = get_sales_history(SalesHistoryInput(sku=input.sku, days=60))
    inv = get_inventory_status(InventoryStatusInput(sku=input.sku))
    if "error" in sales or "error" in inv:
        return {"error": "insufficient data"}

    avg_daily = sales["avg_daily_units"]
    days_of_stock = (inv["current_stock"] / avg_daily) if avg_daily > 0 else float("inf")

    # Slow mover: >90 days of stock on hand, or negative trend + already overstocked
    is_slow_mover = days_of_stock > 90 or (
        sales["trend_last_7_vs_prior_7"] is not None
        and sales["trend_last_7_vs_prior_7"] < -20
        and days_of_stock > 45
    )

    return {
        "sku": input.sku,
        "avg_daily_units": avg_daily,
        "days_of_stock_on_hand": round(days_of_stock, 1) if days_of_stock != float("inf") else None,
        "recent_trend_pct": sales["trend_last_7_vs_prior_7"],
        "is_slow_mover": is_slow_mover,
    }


def compute_reorder_suggestion(input: ReorderSuggestionInput) -> dict:
    """
    Suggest a reorder quantity based on recent demand velocity, lead time,
    and current stock - mirrors the order-suggestion engine logic
    (demand-driven, adjusted for lead-time coverage).
    """
    sales = get_sales_history(SalesHistoryInput(sku=input.sku, days=30))
    inv = get_inventory_status(InventoryStatusInput(sku=input.sku))
    slow = check_slow_mover(SlowMoverCheckInput(sku=input.sku))

    if "error" in sales or "error" in inv:
        return {"error": "insufficient data"}

    avg_daily = sales["avg_daily_units"]
    lead_time = inv["lead_time_days"]
    safety_stock_days = 7

    target_stock = avg_daily * (lead_time + safety_stock_days)
    suggested_qty = max(0, round(target_stock - inv["current_stock"]))

    # Don't suggest reordering a slow mover just because it dipped below an arbitrary threshold
    if slow.get("is_slow_mover"):
        suggested_qty = 0

    product = store.get_product(input.sku)
    est_cost = round(suggested_qty * product["unit_cost"], 2) if product else None

    return {
        "sku": input.sku,
        "avg_daily_units": avg_daily,
        "current_stock": inv["current_stock"],
        "lead_time_days": lead_time,
        "suggested_reorder_qty": suggested_qty,
        "estimated_cost": est_cost,
        "is_slow_mover": slow.get("is_slow_mover", False),
        "reasoning": (
            f"Target coverage = {lead_time}d lead time + {safety_stock_days}d safety stock "
            f"at {avg_daily} units/day avg demand."
            + (" SKU flagged as slow-mover; suppressing reorder." if slow.get("is_slow_mover") else "")
        ),
    }


def check_budget(input: BudgetCheckInput) -> dict:
    """Check whether a proposed spend fits within the department's remaining budget."""
    budget = store.get_budget(input.department)
    if not budget:
        return {"error": f"No budget record for department '{input.department}'"}
    remaining = budget["budget_remaining"]
    fits = input.amount <= remaining
    return {
        "department": input.department,
        "requested_amount": input.amount,
        "budget_remaining": remaining,
        "fits_within_budget": fits,
        "shortfall": round(input.amount - remaining, 2) if not fits else 0,
    }


def draft_purchase_order(input: DraftPOInput) -> dict:
    """Create a draft PO record (not yet committed) for a SKU/quantity."""
    product = store.get_product(input.sku)
    if not product:
        return {"error": f"Unknown SKU {input.sku}"}
    total_cost = round(input.quantity * product["unit_cost"], 2)
    return {
        "sku": input.sku,
        "product_name": product["name"],
        "department": product["department"],
        "quantity": input.quantity,
        "unit_cost": product["unit_cost"],
        "total_cost": total_cost,
        "status": "DRAFT",
    }


# ---------- Tool registry (name -> (fn, input_schema)) ----------
# This is what the planner loop will iterate over to build the LLM tool-calling schema.

TOOL_REGISTRY = {
    "resolve_sku": (resolve_sku, SkuLookupInput),
    "get_sales_history": (get_sales_history, SalesHistoryInput),
    "get_inventory_status": (get_inventory_status, InventoryStatusInput),
    "check_slow_mover": (check_slow_mover, SlowMoverCheckInput),
    "compute_reorder_suggestion": (compute_reorder_suggestion, ReorderSuggestionInput),
    "check_budget": (check_budget, BudgetCheckInput),
    "draft_purchase_order": (draft_purchase_order, DraftPOInput),
}
