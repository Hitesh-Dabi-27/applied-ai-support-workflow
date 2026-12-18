ORDERS_DB = {
    "ORD-101": {"status": "Delivered", "eta": "Delivered on 12 Dec", "item": "Mechanical Keyboard"},
    "ORD-102": {"status": "Shipped", "eta": "Arriving tomorrow", "item": "USB-C Hub"},
    "ORD-103": {"status": "Processing", "eta": "Dispatches in 24 hours", "item": "Laptop Stand"},
}


def check_order_status(order_id: str) -> dict:
    """Look up live shipping status and ETA for a customer order ID like ORD-101."""
    key = order_id.strip().upper()
    order = ORDERS_DB.get(key)
    if not order:
        return {"order_id": key, "found": False, "message": "Order ID not found."}
    return {"order_id": key, "found": True, **order}