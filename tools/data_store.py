"""
Lightweight in-memory data store for the synthetic ERP data.
Loads CSVs once and exposes simple lookup methods.
No pandas dependency required here - keeps tool functions fast and dependency-light.
"""

import csv
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


class DataStore:
    def __init__(self):
        self.products = {}          # sku -> dict
        self.inventory = {}         # sku -> dict
        self.budgets = {}           # department -> dict
        self.sales_by_sku = defaultdict(list)  # sku -> list of (date, units)
        self._load()

    def _load(self):
        with open(DATA_DIR / "products.csv") as f:
            for row in csv.DictReader(f):
                self.products[row["sku"]] = {
                    "sku": row["sku"],
                    "name": row["name"],
                    "department": row["department"],
                    "unit_cost": float(row["unit_cost"]),
                }

        with open(DATA_DIR / "inventory.csv") as f:
            for row in csv.DictReader(f):
                self.inventory[row["sku"]] = {
                    "current_stock": int(row["current_stock"]),
                    "reorder_threshold": int(row["reorder_threshold"]),
                    "lead_time_days": int(row["lead_time_days"]),
                }

        with open(DATA_DIR / "budgets.csv") as f:
            for row in csv.DictReader(f):
                self.budgets[row["department"]] = {
                    "period": row["period"],
                    "budget_remaining": float(row["budget_remaining"]),
                }

        with open(DATA_DIR / "sales_history.csv") as f:
            for row in csv.DictReader(f):
                d = datetime.strptime(row["date"], "%Y-%m-%d").date()
                self.sales_by_sku[row["sku"]].append((d, int(row["units_sold"])))

        for sku in self.sales_by_sku:
            self.sales_by_sku[sku].sort(key=lambda t: t[0])

    def get_product(self, sku):
        return self.products.get(sku)

    def find_sku_by_name(self, name_fragment: str):
        """Fuzzy-ish lookup so the agent can resolve 'jacket' -> SKU-3002 etc."""
        name_fragment = name_fragment.lower()
        matches = [
            p for p in self.products.values()
            if name_fragment in p["name"].lower()
        ]
        return matches

    def get_sales_window(self, sku: str, days: int):
        history = self.sales_by_sku.get(sku, [])
        if not history:
            return []
        cutoff = history[-1][0] - __import__("datetime").timedelta(days=days)
        return [(d, u) for d, u in history if d >= cutoff]

    def get_inventory(self, sku: str):
        return self.inventory.get(sku)

    def get_budget(self, department: str):
        return self.budgets.get(department)

    def spend_budget(self, department: str, amount: float):
        """Mutates in-memory budget - simulates committing a PO. Not persisted to disk."""
        if department in self.budgets:
            self.budgets[department]["budget_remaining"] -= amount


# Singleton used across tools/agent for this process
store = DataStore()
