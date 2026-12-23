"""Mine candidate rules from labelled history with shallow decision trees.

Trees are fitted on the training period, candidates are filtered and ranked on the
validation period, and the numbers shown to the analyst come from the test period, which
played no part in finding them.
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from models.features import BINARY, LABELS, NUMERIC
from rules.rules_engine import (describe, load_features, load_rules, parse_conditions,
                                precision_recall, rule_mask)
from utils import db


def _design_matrix(df):
    dummies = pd.get_dummies(df["merchant_category"], prefix="category", prefix_sep="=")
    return pd.concat([df[NUMERIC], dummies], axis=1).astype(float)


def _condition(x, column, above, threshold):
    """Turn a tree split into a readable rule condition with a value seen in the data."""
    if column.startswith("category="):
        return {"field": "merchant_category", "op": "==" if above else "!=",
                "value": column.split("=", 1)[1]}
    if column in BINARY:
        return {"field": column, "op": "==", "value": int(above)}
    values = x[column].to_numpy()
    value = values[values > threshold].min() if above else values[values <= threshold].max()
    # Round outwards so the rule still covers the rows the tree put on this side.
    value = (np.floor if above else np.ceil)(value * 100) / 100
    return {"field": column, "op": ">=" if above else "<=", "value": float(value)}


def _simplify(conditions):
    """Keep only the tightest bound per field and operator."""
    kept = {}
    for c in conditions:
        key = (c["field"], c["op"]) if c["op"] != "!=" else (c["field"], c["op"], c["value"])
        old = kept.get(key)
        if old is None or (c["op"] == ">=" and c["value"] > old["value"]) or (
                c["op"] == "<=" and c["value"] < old["value"]):
            kept[key] = c
    return list(kept.values())


def _tree_paths(x, y):
    """Condition lists for every node of several shallow trees."""
    columns = list(x.columns)
    paths = []
    remaining = columns
    # Removing each tree's root feature afterwards forces the next tree to find other signals.
    for _ in range(5):
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced",
                                      random_state=0).fit(x[remaining], y).tree_
        if tree.feature[0] < 0:
            break

        def walk(node, conditions):
            if conditions:
                paths.append(_simplify(conditions))
            if tree.children_left[node] < 0:
                return
            column, threshold = remaining[tree.feature[node]], tree.threshold[node]
            walk(tree.children_left[node], conditions + [_condition(x, column, False, threshold)])
            walk(tree.children_right[node], conditions + [_condition(x, column, True, threshold)])

        walk(0, [])
        root = remaining[tree.feature[0]]
        remaining = [c for c in remaining if c != root]
    return paths


def mine_rules(df, existing=(), limit=8, min_precision=0.3, min_flagged=5):
    """Return candidate rules for a feature table with `split` and `is_fraud` columns."""
    train, validation, test = (df[df["split"] == s] for s in ("train", "validation", "test"))
    if train["is_fraud"].nunique() < 2:
        return []
    seen = {rule_mask(df, rule["conditions"]).tobytes() for rule in existing}
    candidates = []
    for conditions in _tree_paths(_design_matrix(train), train["is_fraud"]):
        conditions = parse_conditions(conditions)
        mask = rule_mask(df, conditions)
        if mask.tobytes() in seen:
            continue
        seen.add(mask.tobytes())
        on_validation = precision_recall(mask[df["split"] == "validation"], validation["is_fraud"])
        if on_validation["flagged"] < min_flagged or on_validation["precision"] < min_precision:
            continue
        p, r = on_validation["precision"], on_validation["recall"]
        candidates.append((2 * p * r / (p + r) if p + r else 0, len(candidates), conditions, mask, p))

    results = []
    covered = []
    for _, _, conditions, mask, validation_precision in sorted(candidates, reverse=True):
        # Skip near-duplicates: rules flagging almost the same transactions add nothing.
        if any((mask & other).sum() / (mask | other).sum() > 0.8 for other in covered):
            continue
        covered.append(mask)
        results.append({
            "name": " and ".join(LABELS[c["field"]] for c in conditions),
            "conditions": conditions,
            "text": describe(conditions),
            "risk_weight": round(min(0.9, validation_precision), 2),
            "flagged_total": int(mask.sum()),
            **precision_recall(mask[df["split"] == "test"], test["is_fraud"]),
        })
        if len(results) == limit:
            break
    return results


def suggest_rules(limit=8):
    with db.connect() as conn:
        df = load_features(conn)
        existing = load_rules(conn)
    return mine_rules(df, existing, limit)
