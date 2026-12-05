"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

from benchmarks.tau2_bench_lite import WRITE_TOOLS

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    if name not in WRITE_TOOLS:
        return []
    order = db["orders"].get(arguments.get("order_id"))
    if order is None:
        return ["R0"]

    status = order["status"]
    if name == "cancel_pending_order":
        allowed = arguments.get("reason") in ALLOWED_CANCEL_REASONS
        return [] if status == "pending" and allowed else ["R1"]
    if name == "modify_pending_order_address":
        return [] if status == "pending" else ["R2"]
    if name == "return_delivered_order_items":
        payment = arguments.get("payment_method_id")
        history = order.get("payment_history", [])
        original = history[0].get("payment_method_id") if history else None
        methods = db["users"][order["user_id"]]["payment_methods"]
        own_gift_card = isinstance(payment, str) and payment.startswith("gift_card_") and payment in methods
        original_payment = original is not None and payment == original
        return [] if status == "delivered" and (original_payment or own_gift_card) else ["R3"]

    old_items, new_items = arguments.get("item_ids"), arguments.get("new_item_ids")
    if (status != "delivered" or not isinstance(old_items, list) or not isinstance(new_items, list)
            or not old_items or len(old_items) != len(new_items)):
        return ["R4"]
    products = {item["item_id"]: item["product_id"] for item in order["items"]}
    for old, new in zip(old_items, new_items):
        product = db["products"].get(products.get(old), {})
        variant = product.get("variants", {}).get(new, {})
        if old == new or not variant.get("available"):
            return ["R4"]
    return []
