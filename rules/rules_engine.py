"""Rules are data, not SQL.

A rule is a list of conditions, all of which must hold:
    [{"field": "amount", "op": ">=", "value": 1000}, ...]
Fields and operators come from fixed lists and are applied with pandas, so nothing an
analyst types is ever executed.
"""
import json
import math
import operator

import numpy as np
import pandas as pd

import config
from models.features import CATEGORICAL, FEATURES, LABELS
from utils import db

NUMERIC_OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt,
               "==": operator.eq}
CATEGORY_OPS = ["==", "!=", "in", "not in"]
MAX_CONDITIONS = 4

SEED_RULES = [
    ("High amount", "Amount of 1000 or more", [("amount", ">=", 1000)], 0.5),
    ("Spend spike", "Amount at least 4x the user's past average", [("amount_vs_user_avg", ">=", 4)], 0.6),
    ("Foreign transaction", "Outside the user's home country", [("is_foreign", "==", 1)], 0.3),
    ("New device", "Device never seen for this user", [("is_new_device", "==", 1)], 0.4),
    ("Rapid succession", "Three or more transactions within an hour", [("tx_last_hour", ">=", 3)], 0.6),
    ("High-risk merchant", "Gambling, crypto, money transfer or jewelry",
     [("merchant_category", "in", ["gambling", "crypto", "money_transfer", "jewelry"])], 0.3),
    ("Multiple countries", "Two or more countries within 24 hours", [("countries_last_24h", ">=", 2)], 0.5),
    ("Unusual merchant", "Category the user has not used before", [("is_new_category", "==", 1)], 0.2),
]


def parse_conditions(conditions):
    """Validate untrusted conditions and return them normalised. Raises ValueError."""
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= MAX_CONDITIONS:
        raise ValueError(f"A rule needs between 1 and {MAX_CONDITIONS} conditions.")
    clean = []
    for condition in conditions:
        if not isinstance(condition, dict):
            raise ValueError("Each condition needs a field, an operator and a value.")
        field, op, value = condition.get("field"), condition.get("op"), condition.get("value")
        if field not in FEATURES:
            raise ValueError(f"Unknown field: {field!r}")
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{LABELS[field]}: a value is required.")
        if field in CATEGORICAL:
            if op not in CATEGORY_OPS:
                raise ValueError(f"{LABELS[field]}: use one of {', '.join(CATEGORY_OPS)}.")
            items = value if isinstance(value, list) else str(value).split(",")
            items = [str(v).strip() for v in items if str(v).strip()]
            if not items or (op in ("==", "!=") and len(items) != 1):
                raise ValueError(f"{LABELS[field]}: give one value, or use 'in' for a list.")
            value = items if op in ("in", "not in") else items[0]
        else:
            if op not in NUMERIC_OPS:
                raise ValueError(f"{LABELS[field]}: use one of {', '.join(NUMERIC_OPS)}.")
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{LABELS[field]}: {value!r} is not a number.") from None
            if not math.isfinite(value):
                raise ValueError(f"{LABELS[field]}: the value must be finite.")
            value = int(value) if value == int(value) else value
        clean.append({"field": field, "op": op, "value": value})
    return clean


def describe(conditions):
    text = []
    for c in conditions:
        value = ", ".join(c["value"]) if isinstance(c["value"], list) else c["value"]
        text.append(f"{c['field']} {c['op']} {value}")
    return " AND ".join(text)


def rule_mask(features: pd.DataFrame, conditions) -> np.ndarray:
    """Boolean array: which rows satisfy every condition."""
    mask = np.ones(len(features), dtype=bool)
    for c in parse_conditions(conditions):
        column, op, value = features[c["field"]], c["op"], c["value"]
        if c["field"] in CATEGORICAL:
            hit = column.isin(value if isinstance(value, list) else [value])
            hit = ~hit if op in ("!=", "not in") else hit
        else:
            hit = NUMERIC_OPS[op](column, value)
        mask &= np.asarray(hit, dtype=bool)
    return mask


def rule_score(weights) -> float:
    """Noisy-OR: each extra rule raises the score, which stays within [0, 1]."""
    return float(1 - np.prod([1 - w for w in weights]))


def combine_scores(ml_score, rules_score):
    """Rules can only raise the model's score. Works on floats and arrays."""
    return 1 - (1 - ml_score) * (1 - config.RULE_INFLUENCE * rules_score)


def load_rules(conn, active_only=False):
    sql = ("SELECT rule_id, name, description, conditions, risk_weight, is_active, source "
           "FROM rules" + (" WHERE is_active = 1" if active_only else "") + " ORDER BY rule_id")
    columns = ["rule_id", "name", "description", "conditions", "risk_weight", "is_active", "source"]
    rules = [dict(zip(columns, row)) for row in conn.execute(sql)]
    for rule in rules:
        rule["conditions"] = json.loads(rule["conditions"])
    return rules


def load_features(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT f.*, t.is_fraud, t.split, t.ml_score FROM features f "
        "JOIN transactions t USING (transaction_id) ORDER BY f.transaction_id", conn)


def rescore(conn):
    """Recompute rule hits, scores and alerts for every transaction. Safe to run repeatedly."""
    df = load_features(conn)
    threshold = float(conn.execute("SELECT value FROM meta WHERE key='alert_threshold'").fetchone()[0])
    not_firing = np.ones(len(df))
    hits = []
    for rule in load_rules(conn, active_only=True):
        mask = rule_mask(df, rule["conditions"])
        not_firing[mask] *= 1 - rule["risk_weight"]
        hits.extend((tid, rule["rule_id"]) for tid in df.loc[mask, "transaction_id"])
    scores = 1 - not_firing
    final = combine_scores(df["ml_score"].to_numpy(), scores)

    conn.execute("DELETE FROM rule_hits")
    conn.executemany("INSERT INTO rule_hits VALUES (?, ?)", hits)
    conn.executemany(
        "UPDATE transactions SET rule_score = ?, final_risk_score = ? WHERE transaction_id = ?",
        zip(scores.tolist(), final.tolist(), df["transaction_id"]))
    # Existing alerts keep their status and notes; only the score is refreshed.
    conn.executemany(
        "INSERT INTO alerts (transaction_id, risk_score, created_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(transaction_id) DO UPDATE SET risk_score = excluded.risk_score",
        [(t, float(s)) for t, s in zip(df["transaction_id"], final) if s >= threshold])
    # Drop alerts that fell below the threshold unless an analyst has worked on them.
    conn.execute(
        "DELETE FROM alerts WHERE status = 'open' AND notes IS NULL AND transaction_id IN "
        "(SELECT transaction_id FROM transactions WHERE final_risk_score < ?)", (threshold,))


def save_rule(rule_id, name, description, conditions, risk_weight, is_active, source="analyst"):
    """Create (rule_id None) or update a rule, then rescore. Returns the rule id."""
    name = (name or "").strip()
    if not name:
        raise ValueError("Give the rule a name.")
    conditions = parse_conditions(conditions)
    try:
        risk_weight = float(risk_weight)
    except (TypeError, ValueError):
        raise ValueError("Weight must be a number between 0 and 1.") from None
    if not 0 <= risk_weight <= 1:
        raise ValueError("Weight must be a number between 0 and 1.")
    description = (description or "").strip()
    with db.connect() as conn:
        old = conn.execute("SELECT description, conditions FROM rules WHERE rule_id = ?",
                           (rule_id,)).fetchone()
        # An untouched description would go on explaining the conditions it used to have.
        if old and description == old[0] and conditions != json.loads(old[1]):
            description = ""
        values = (name, description or describe(conditions), json.dumps(conditions), risk_weight,
                  int(bool(is_active)))
        clash = conn.execute("SELECT rule_id FROM rules WHERE name = ?", (name,)).fetchone()
        if clash and clash[0] != rule_id:
            raise ValueError(f"A rule named {name!r} already exists.")
        if rule_id is None:
            rule_id = conn.execute(
                "INSERT INTO rules (name, description, conditions, risk_weight, is_active, source, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
                values + (source,)).lastrowid
        else:
            changed = conn.execute(
                "UPDATE rules SET name=?, description=?, conditions=?, risk_weight=?, is_active=? "
                "WHERE rule_id=?", values + (rule_id,)).rowcount
            if not changed:
                raise ValueError("That rule no longer exists.")
        rescore(conn)
    return rule_id


def precision_recall(flagged, labels):
    flagged, labels = np.asarray(flagged, bool), np.asarray(labels, bool)
    true_positive = int((flagged & labels).sum())
    return {
        "flagged": int(flagged.sum()),
        "precision": true_positive / flagged.sum() if flagged.any() else 0.0,
        "recall": true_positive / labels.sum() if labels.any() else 0.0,
    }
