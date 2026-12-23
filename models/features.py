"""Behavioural features. Each one uses only what was known when the transaction happened."""
from collections import deque

import pandas as pd

NUMERIC = ["amount", "amount_vs_user_avg", "hour", "is_foreign", "is_new_device", "is_public_ip",
           "is_new_category", "tx_last_hour", "countries_last_24h", "account_age_days"]
CATEGORICAL = ["merchant_category"]
FEATURES = NUMERIC + CATEGORICAL
BINARY = ["is_foreign", "is_new_device", "is_public_ip", "is_new_category"]

LABELS = {
    "amount": "Amount", "amount_vs_user_avg": "Amount / user's past average", "hour": "Hour of day",
    "is_foreign": "Outside home country", "is_new_device": "Device new for user",
    "is_public_ip": "Public IP", "is_new_category": "Category new for user",
    "tx_last_hour": "User's transactions in last hour",
    "countries_last_24h": "User's countries in last 24h",
    "account_age_days": "Account age (days)", "merchant_category": "Merchant category",
}


def build_features(transactions: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per transaction, keyed by transaction_id."""
    df = transactions.merge(users, on="user_id", how="left", validate="many_to_one")
    df["when"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["when", "transaction_id"], kind="stable")

    history = {}
    rows = []
    for tx in df.itertuples(index=False):
        past = history.setdefault(tx.user_id, {
            "count": 0, "total": 0.0, "devices": set(), "categories": set(), "recent": deque()})
        recent = past["recent"]
        while recent and tx.when - recent[0][0] > pd.Timedelta(hours=24):
            recent.popleft()
        seen = past["count"] > 0
        rows.append({
            "transaction_id": tx.transaction_id,
            "amount": tx.amount,
            "amount_vs_user_avg": tx.amount / (past["total"] / past["count"]) if seen else 1.0,
            "hour": tx.when.hour,
            "is_foreign": int(tx.country != tx.country_of_residence),
            "is_new_device": int(seen and tx.device_id not in past["devices"]),
            "is_public_ip": int(not tx.ip_address.startswith("192.168.")),
            "is_new_category": int(seen and tx.merchant_category not in past["categories"]),
            "tx_last_hour": 1 + sum(tx.when - t <= pd.Timedelta(hours=1) for t, _ in recent),
            "countries_last_24h": len({c for _, c in recent} | {tx.country}),
            "account_age_days": tx.account_age_days,
            "merchant_category": tx.merchant_category,
        })
        past["count"] += 1
        past["total"] += tx.amount
        past["devices"].add(tx.device_id)
        past["categories"].add(tx.merchant_category)
        recent.append((tx.when, tx.country))
    return pd.DataFrame(rows)
