"""Build the demo: synthetic data, features, model, scores, alerts.

    python -m scripts.setup_database
"""
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

import config
from models import fraud_detector
from models.features import build_features
from rules.rules_engine import SEED_RULES, parse_conditions, rescore
from scripts.generate_data import generate
from utils import db


def time_split(n):
    """Labels for n time-ordered rows."""
    train_end = int(n * config.TRAIN_FRACTION)
    validation_end = int(n * (config.TRAIN_FRACTION + config.VALIDATION_FRACTION))
    return np.array(["train"] * train_end + ["validation"] * (validation_end - train_end)
                    + ["test"] * (n - validation_end))


def best_threshold(labels, scores):
    """Threshold with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def build(**data_options):
    """Create the database and model under FRAUD_HOME, replacing any earlier build."""
    import sqlite3

    config.home().mkdir(parents=True, exist_ok=True)
    target, partial = config.db_path(), config.home() / "fraud.db.partial"
    partial.unlink(missing_ok=True)

    print("Generating synthetic data...")
    transactions, users = generate(**data_options)
    transactions["split"] = time_split(len(transactions))  # already in time order
    print("Computing features...")
    features = build_features(transactions, users)
    features = features.set_index("transaction_id").loc[transactions["transaction_id"]].reset_index()

    print("Training the model on the earliest period...")
    train_rows = transactions["split"].to_numpy() == "train"
    model = fraud_detector.train(features[train_rows], transactions.loc[train_rows, "is_fraud"])
    transactions["ml_score"] = model.predict(features)

    conn = sqlite3.connect(partial)
    try:
        with conn:
            conn.executescript(db.SCHEMA)
            users.to_sql("users", conn, if_exists="append", index=False)
            transactions.to_sql("transactions", conn, if_exists="append", index=False)
            features.to_sql("features", conn, if_exists="append", index=False)
            for name, description, conditions, weight in SEED_RULES:
                clean = parse_conditions([dict(zip(("field", "op", "value"), c)) for c in conditions])
                conn.execute(
                    "INSERT INTO rules (name, description, conditions, risk_weight, source, "
                    "created_at) VALUES (?, ?, ?, ?, 'built-in', datetime('now'))",
                    (name, description, json.dumps(clean), weight))
            # First pass gets rule scores; the alert threshold is then chosen on validation.
            db.set_meta(conn, "alert_threshold", 2.0)
            rescore(conn)
            rows = conn.execute("SELECT is_fraud, final_risk_score, rule_score FROM transactions "
                                "WHERE split = 'validation'").fetchall()
            labels, final, rules_only = (np.array(column) for column in zip(*rows))
            db.set_meta(conn, "alert_threshold", best_threshold(labels, final))
            db.set_meta(conn, "model_threshold", best_threshold(
                labels, transactions.loc[transactions["split"] == "validation", "ml_score"]))
            db.set_meta(conn, "rule_threshold", best_threshold(labels, rules_only))
            rescore(conn)
    finally:
        conn.close()

    fraud_detector.save(model)
    os.replace(partial, target)  # a half-built database is never picked up
    print(f"Built {target}")


def is_built():
    return config.db_path().exists() and config.model_path().exists()


def evaluate():
    """Held-out (test period) metrics for the model, the rules and the combined score."""
    df = db.query_df("SELECT is_fraud, ml_score, rule_score, final_risk_score FROM transactions "
                     "WHERE split = 'test'")
    result = {"transactions": len(df), "fraud": int(df["is_fraud"].sum()), "rows": []}
    for label, column, key in (("Boosted trees", "ml_score", "model_threshold"),
                               ("Rules", "rule_score", "rule_threshold"),
                               ("Combined", "final_risk_score", "alert_threshold")):
        threshold = float(db.get_meta(key))
        flagged = df[column] >= threshold
        caught = int((flagged & (df["is_fraud"] == 1)).sum())
        result["rows"].append({
            "scorer": label,
            "average_precision": float(average_precision_score(df["is_fraud"], df[column])),
            "threshold": threshold,
            "precision": caught / max(int(flagged.sum()), 1),
            "recall": caught / max(result["fraud"], 1),
            "flagged": int(flagged.sum()),
        })
    return result


if __name__ == "__main__":
    build()
    report = evaluate()
    print(f"\nTest period: {report['transactions']} synthetic transactions, {report['fraud']} fraud")
    for row in report["rows"]:
        print(f"  {row['scorer']:<14} AP={row['average_precision']:.3f}  "
              f"precision={row['precision']:.3f}  recall={row['recall']:.3f}  "
              f"flagged={row['flagged']}  threshold={row['threshold']:.3f}")
