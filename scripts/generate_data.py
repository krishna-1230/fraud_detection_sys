"""Synthetic transactions with fraud that overlaps legitimate behaviour.

Real customers also travel, change phones, shop from public networks and make large
purchases, so no single column separates the classes. Everything here is invented.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

HOME_COUNTRIES = ["US", "CA", "UK", "FR", "DE", "AU", "JP"]
OTHER_COUNTRIES = ["BR", "CN", "ID", "RU", "NG", "UA"]
CATEGORIES = ["grocery", "restaurant", "retail", "electronics", "travel", "gas", "utilities",
              "healthcare", "entertainment", "subscription"]
RISKY_CATEGORIES = ["gambling", "crypto", "money_transfer", "jewelry"]
# Fixed so that the same seed always gives the same dataset.
END = datetime(2025, 6, 30)
DAYS = 90


def generate(num_users=1000, num_transactions=20000, fraud_rate=0.025, seed=7):
    """Return (transactions, users) DataFrames."""
    rng = np.random.default_rng(seed)
    pick = lambda options: str(rng.choice(options))
    chance = lambda p: bool(rng.random() < p)
    device = lambda: f"DEV{rng.integers(10**8, 10**9)}"

    users = []
    for i in range(num_users):
        users.append({
            "user_id": f"U{i + 1:06d}",
            "country_of_residence": pick(HOME_COUNTRIES),
            "account_age_days": int(rng.integers(30, 3650)),
            "account_type": pick(["standard", "premium", "business"]),
            "typical": float(rng.lognormal(4.3, 0.7)),
            "categories": rng.choice(CATEGORIES, rng.integers(3, 7), replace=False),
            "devices": [device() for _ in range(rng.integers(1, 3))],
        })

    rows = []

    def add(user, when, amount, category, country, device_id, public_ip, is_fraud):
        prefix = f"{rng.integers(11, 224)}.{rng.integers(0, 256)}" if public_ip else "192.168"
        rows.append({
            "user_id": user["user_id"], "timestamp": when,
            "amount": round(max(0.5, float(amount)), 2), "merchant_category": category,
            "country": country, "device_id": device_id,
            "ip_address": f"{prefix}.{rng.integers(0, 256)}.{rng.integers(1, 255)}",
            "is_fraud": int(is_fraud),
        })

    def random_time():
        return END - timedelta(seconds=float(rng.random()) * DAYS * 86400)

    def legit(user, when):
        amount = user["typical"] * rng.lognormal(0, 0.45)
        if chance(0.02):
            amount *= rng.uniform(4, 10)
        category = pick(user["categories"])
        if chance(0.08):
            category = pick(CATEGORIES + RISKY_CATEGORIES)
        country = user["country_of_residence"]
        if chance(0.04):
            country = pick(HOME_COUNTRIES + OTHER_COUNTRIES)
        if chance(0.02):
            user["devices"].append(device())
            device_id = user["devices"][-1]
        else:
            device_id = pick(user["devices"])
        add(user, when, amount, category, country, device_id, chance(0.2), False)

    num_fraud = int(num_transactions * fraud_rate)
    num_legit = num_transactions - num_fraud
    made = 0
    while made < num_legit:
        user = users[rng.integers(num_users)]
        when = random_time()
        # A shopping spree: several purchases close together, all genuine.
        size = int(rng.integers(3, 6)) if chance(0.01) else 1
        for _ in range(min(size, num_legit - made)):
            legit(user, when)
            when += timedelta(minutes=float(rng.uniform(2, 20)))
            made += 1

    made = 0
    while made < num_fraud:
        user = users[rng.integers(num_users)]
        when, home = random_time(), user["country_of_residence"]
        scenario = pick(["takeover", "card_testing", "abroad", "cash_out", "low_and_slow"])
        if scenario == "takeover":
            add(user, when, user["typical"] * rng.uniform(2, 10),
                pick(RISKY_CATEGORIES + ["electronics"]), home,
                device() if chance(0.75) else pick(user["devices"]), chance(0.8), True)
        elif scenario == "card_testing":
            fake = device() if chance(0.6) else pick(user["devices"])
            for _ in range(min(int(rng.integers(3, 7)), num_fraud - made - 1)):
                add(user, when, rng.uniform(1, 25), pick(["subscription", "entertainment", "retail"]),
                    home, fake, chance(0.7), True)
                when += timedelta(minutes=float(rng.uniform(1, 9)))
                made += 1
            add(user, when, user["typical"] * rng.uniform(1.5, 6), pick(["electronics", "retail"]),
                home, fake, chance(0.7), True)
        elif scenario == "abroad":
            add(user, when, user["typical"] * rng.uniform(1.5, 8),
                pick(["travel", "jewelry", "retail", "electronics"]), pick(OTHER_COUNTRIES),
                pick(user["devices"]) if chance(0.5) else device(), chance(0.7), True)
        elif scenario == "cash_out":
            add(user, when, user["typical"] * rng.uniform(4, 15), pick(RISKY_CATEGORIES),
                home, pick(user["devices"]), chance(0.4), True)
        else:
            add(user, when, user["typical"] * rng.uniform(0.8, 3),
                pick(list(user["categories"]) + RISKY_CATEGORIES), home,
                pick(user["devices"]), chance(0.5), True)
        made += 1

    tx = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
    tx["timestamp"] = tx["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    # IDs are assigned after sorting so that they carry no information about the label.
    tx.insert(0, "transaction_id", [f"T{i:08d}" for i in range(len(tx))])
    columns = ["user_id", "country_of_residence", "account_age_days", "account_type"]
    return tx, pd.DataFrame(users)[columns]
