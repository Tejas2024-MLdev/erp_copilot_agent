"""
Synthetic ERP data generator.

Generates realistic-looking (but fake) ERP data:
- products.csv        : SKU catalog with category, unit cost, department
- sales_history.csv    : daily sales per SKU over 12 months, with seasonality
- inventory.csv        : current stock, reorder threshold, lead time per SKU
- budgets.csv          : department spend budgets for the current period

Run: python generate_data.py
"""

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

OUT_DIR = Path(__file__).parent
DAYS_OF_HISTORY = 365
START_DATE = date.today() - timedelta(days=DAYS_OF_HISTORY)

DEPARTMENTS = ["Electronics", "Home & Kitchen", "Apparel", "Stationery"]

# (sku, name, department, unit_cost, base_daily_demand, seasonality_amplitude, trend)
PRODUCTS = [
    ("SKU-1001", "Wireless Mouse",        "Electronics",     8.5,  12, 0.3, 0.02),
    ("SKU-1002", "USB-C Hub",             "Electronics",     15.0, 8,  0.2, 0.05),
    ("SKU-1003", "Bluetooth Speaker",     "Electronics",     22.0, 6,  0.6, 0.00),  # holiday spike
    ("SKU-1004", "Laptop Stand",          "Electronics",     18.0, 5,  0.1, -0.03), # declining
    ("SKU-2001", "Non-stick Pan Set",     "Home & Kitchen",  30.0, 4,  0.4, 0.01),
    ("SKU-2002", "Electric Kettle",       "Home & Kitchen",  20.0, 7,  0.3, 0.00),
    ("SKU-2003", "Air Fryer",             "Home & Kitchen",  45.0, 3,  0.7, 0.04),
    ("SKU-2004", "Table Lamp",            "Home & Kitchen",  12.0, 6,  0.2, -0.05),  # slow mover
    ("SKU-3001", "Cotton T-Shirt",        "Apparel",         6.0,  20, 0.5, 0.00),
    ("SKU-3002", "Winter Jacket",         "Apparel",         40.0, 3,  0.9, 0.00),  # very seasonal
    ("SKU-3003", "Running Shoes",         "Apparel",         35.0, 5,  0.3, 0.02),
    ("SKU-4001", "Notebook Pack",         "Stationery",      3.0,  15, 0.2, 0.01),
    ("SKU-4002", "Gel Pens (10pk)",       "Stationery",      2.5,  18, 0.15,0.00),
    ("SKU-4003", "Desk Organizer",        "Stationery",      9.0,  2,  0.1, -0.08),  # slow mover / decline
]


def seasonal_multiplier(day_index: int, amplitude: float, phase_shift_days: int = 0) -> float:
    """Simple annual seasonality curve, peaking once a year."""
    angle = 2 * math.pi * ((day_index + phase_shift_days) / 365.0)
    return 1.0 + amplitude * math.sin(angle)


def generate_products():
    path = OUT_DIR / "products.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sku", "name", "department", "unit_cost"])
        for sku, name, dept, cost, *_ in PRODUCTS:
            w.writerow([sku, name, dept, cost])
    print(f"Wrote {path}")


def generate_sales_history():
    path = OUT_DIR / "sales_history.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "sku", "units_sold"])
        for sku, name, dept, cost, base_demand, amplitude, trend in PRODUCTS:
            # give winter jacket / speaker a phase shift so peaks land in different months
            phase = 300 if "Jacket" in name else (60 if "Speaker" in name else 0)
            for day_index in range(DAYS_OF_HISTORY):
                d = START_DATE + timedelta(days=day_index)
                seasonal = seasonal_multiplier(day_index, amplitude, phase)
                trend_mult = 1.0 + trend * (day_index / 365.0)
                noise = random.gauss(1.0, 0.25)
                units = max(0, round(base_demand * seasonal * trend_mult * noise))
                # weekends slightly higher for apparel/home, lower for stationery (office-driven)
                weekday = d.weekday()
                if dept == "Stationery" and weekday >= 5:
                    units = round(units * 0.4)
                elif dept in ("Apparel", "Home & Kitchen") and weekday >= 5:
                    units = round(units * 1.2)
                w.writerow([d.isoformat(), sku, units])
    print(f"Wrote {path}")


def generate_inventory():
    path = OUT_DIR / "inventory.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sku", "current_stock", "reorder_threshold", "lead_time_days"])
        for sku, name, dept, cost, base_demand, amplitude, trend in PRODUCTS:
            # slow movers get deliberately over-stocked; a couple of items are near-critical
            if trend < -0.04:
                stock = random.randint(150, 300)   # overstocked slow mover
            elif sku in ("SKU-1003", "SKU-3002"):
                stock = random.randint(5, 15)       # seasonal item, low stock going into demand spike
            else:
                stock = random.randint(20, 80)
            reorder_threshold = round(base_demand * random.uniform(7, 14))  # ~1-2 weeks of demand
            lead_time = random.choice([3, 5, 7, 10, 14])
            w.writerow([sku, stock, reorder_threshold, lead_time])
    print(f"Wrote {path}")


def generate_budgets():
    path = OUT_DIR / "budgets.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["department", "period", "budget_remaining"])
        period = date.today().strftime("%Y-%m")
        amounts = {
            "Electronics": 8000,
            "Home & Kitchen": 5000,
            "Apparel": 6000,
            "Stationery": 1500,   # deliberately tight, to trigger escalations
        }
        for dept in DEPARTMENTS:
            w.writerow([dept, period, amounts[dept]])
    print(f"Wrote {path}")


if __name__ == "__main__":
    generate_products()
    generate_sales_history()
    generate_inventory()
    generate_budgets()
    print("\nDone. Files written to", OUT_DIR)
