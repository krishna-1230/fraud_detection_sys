"""Queries, analyst actions and charts behind the dashboard."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from models import explain, fraud_detector
from models.features import FEATURES, LABELS
from rules.rules_engine import load_rules, precision_recall, rule_mask, load_features
from utils import db

ALERT_STATUSES = ["open", "in_progress", "closed"]
RESOLUTIONS = ["confirmed_fraud", "false_positive"]
BLUE, RED = "#2a78d6", "#d9480f"
GROUPS = {
    "country": "t.country",
    "merchant_category": "t.merchant_category",
    "amount": "CASE WHEN t.amount < 50 THEN '1. under 50' WHEN t.amount < 200 THEN '2. 50-199' "
              "WHEN t.amount < 500 THEN '3. 200-499' WHEN t.amount < 1000 THEN '4. 500-999' "
              "ELSE '5. 1000 and over' END",
    "time": "substr(t.timestamp, 1, 10)",
}


def get_summary():
    row = db.query_df(
        "SELECT COUNT(*) total, SUM(is_fraud) fraud, AVG(amount) average_amount, "
        "SUM(reviewed) reviewed, "
        "(SELECT COUNT(*) FROM alerts) alerts, "
        "(SELECT COUNT(*) FROM alerts WHERE status != 'closed') open_alerts "
        "FROM transactions").iloc[0]
    return row.to_dict()


def search_transactions(transaction_id=None, user_id=None, risk_range=(0, 1),
                        include_reviewed=False, limit=100):
    sql = ("SELECT transaction_id, user_id, timestamp, amount, merchant_category, country, "
           "final_risk_score, is_fraud, reviewed FROM transactions WHERE 1=1")
    params = {}
    if transaction_id:
        sql += " AND transaction_id LIKE :tid"
        params["tid"] = f"%{transaction_id.strip()}%"
    if user_id:
        sql += " AND user_id LIKE :uid"
        params["uid"] = f"%{user_id.strip()}%"
    if risk_range:
        sql += " AND final_risk_score BETWEEN :low AND :high"
        params["low"], params["high"] = risk_range
    if not include_reviewed:
        sql += " AND reviewed = 0"
    sql += f" ORDER BY final_risk_score DESC, timestamp DESC LIMIT {int(limit)}"
    return db.query_df(sql, params)


def search_alerts(status="open", rule_id="all", min_risk=0, limit=100):
    sql = ("SELECT a.alert_id, a.transaction_id, a.risk_score, a.status, a.resolution, t.amount, "
           "t.merchant_category, t.country, t.timestamp, "
           "(SELECT group_concat(r.name, ', ') FROM rule_hits h JOIN rules r USING (rule_id) "
           " WHERE h.transaction_id = a.transaction_id) AS rules "
           "FROM alerts a JOIN transactions t USING (transaction_id) WHERE 1=1")
    params = {}
    if status and status != "all":
        sql += " AND a.status = :status"
        params["status"] = status
    if rule_id and rule_id != "all":
        sql += (" AND EXISTS (SELECT 1 FROM rule_hits h WHERE h.transaction_id = a.transaction_id "
                "AND h.rule_id = :rule)")
        params["rule"] = int(rule_id)
    if min_risk:
        sql += " AND a.risk_score >= :min"
        params["min"] = float(min_risk)
    sql += f" ORDER BY a.risk_score DESC, a.alert_id LIMIT {int(limit)}"
    return db.query_df(sql, params)


def get_transaction(transaction_id):
    """Transaction, user, fired rules, alert and recent history; None if unknown."""
    df = db.query_df(
        "SELECT t.*, u.account_age_days, u.country_of_residence, u.account_type "
        "FROM transactions t JOIN users u USING (user_id) WHERE transaction_id = ?",
        (transaction_id,))
    if df.empty:
        return None
    details = df.astype(object).where(df.notna(), None).iloc[0].to_dict()
    details["rules"] = db.query_df(
        "SELECT r.name, r.description, r.risk_weight FROM rule_hits h JOIN rules r USING (rule_id) "
        "WHERE h.transaction_id = ? ORDER BY r.risk_weight DESC", (transaction_id,)).to_dict("records")
    alert = db.query_df("SELECT * FROM alerts WHERE transaction_id = ?", (transaction_id,))
    details["alert"] = None if alert.empty else alert.astype(object).where(
        alert.notna(), None).iloc[0].to_dict()
    # Only what had already happened, matching what the features could see.
    details["history"] = db.query_df(
        "SELECT transaction_id, timestamp, amount, merchant_category, country, final_risk_score "
        "FROM transactions WHERE user_id = ? AND timestamp <= ? AND transaction_id != ? "
        "ORDER BY timestamp DESC LIMIT 10",
        (details["user_id"], details["timestamp"], transaction_id)).to_dict("records")
    return details


def get_alert(alert_id):
    df = db.query_df("SELECT * FROM alerts WHERE alert_id = ?", (int(alert_id),))
    return None if df.empty else df.astype(object).where(df.notna(), None).iloc[0].to_dict()


def explain_transaction(transaction_id):
    """Model contributions for one transaction, largest first."""
    model = fraud_detector.load()
    row = db.query_df("SELECT * FROM features WHERE transaction_id = ?", (transaction_id,))
    if row.empty:
        return None
    x = model.encode(row)[0]
    base, contributions = explain.shapley_values(model.log_odds, x, model.background)
    items = [{"feature": f, "label": LABELS[f], "value": row.iloc[0][f], "contribution": float(c)}
             for f, c in zip(FEATURES, contributions)]
    items.sort(key=lambda item: -abs(item["contribution"]))
    log_odds = float(model.log_odds(x[None, :])[0])
    return {"base": float(base), "log_odds": log_odds, "items": items}


def review_transaction(transaction_id, notes=None, verdict=None, reviewed=True):
    """Record an analyst's decision. The synthetic ground truth is left untouched."""
    if verdict not in (None, "fraud", "legitimate"):
        raise ValueError("Unknown verdict.")
    with db.connect() as conn:
        changed = conn.execute(
            "UPDATE transactions SET reviewed = ?, review_notes = ?, "
            "analyst_verdict = COALESCE(?, analyst_verdict) WHERE transaction_id = ?",
            (int(reviewed), (notes or "").strip() or None, verdict, transaction_id)).rowcount
    if not changed:
        raise ValueError(f"Transaction {transaction_id} does not exist.")


def update_alert(alert_id, status, resolution=None, notes=None):
    if status not in ALERT_STATUSES:
        raise ValueError("Choose a status.")
    resolution = resolution or None
    if resolution not in [None, *RESOLUTIONS]:
        raise ValueError("Unknown resolution.")
    if status == "closed" and resolution is None:
        raise ValueError("Choose a resolution before closing an alert.")
    if status != "closed":
        resolution = None
    with db.connect() as conn:
        row = conn.execute("SELECT transaction_id FROM alerts WHERE alert_id = ?",
                           (int(alert_id),)).fetchone()
        if row is None:
            raise ValueError("That alert no longer exists.")
        conn.execute(
            "UPDATE alerts SET status = ?, resolution = ?, notes = ?, updated_at = datetime('now') "
            "WHERE alert_id = ?", (status, resolution, (notes or "").strip() or None, int(alert_id)))
        if resolution:
            verdict = "fraud" if resolution == "confirmed_fraud" else "legitimate"
            conn.execute("UPDATE transactions SET reviewed = 1, analyst_verdict = ? "
                         "WHERE transaction_id = ?", (verdict, row[0]))


def rules_table():
    """Every rule with how often it fires and how it does on the test period."""
    with db.connect() as conn:
        rules = load_rules(conn)
        features = load_features(conn)
    test = features["split"] == "test"
    rows = []
    for rule in rules:
        mask = rule_mask(features, rule["conditions"])
        stats = precision_recall(mask[test], features.loc[test, "is_fraud"])
        rows.append({**rule, "hits": int(mask.sum()), **stats})
    return rows


def breakdown(group):
    if group not in GROUPS:
        raise ValueError("Choose an analysis type.")
    order = "name" if group in ("amount", "time") else "fraud_rate DESC"
    return db.query_df(
        f"SELECT {GROUPS[group]} AS name, COUNT(*) AS transactions, SUM(t.is_fraud) AS fraud, "
        "100.0 * AVG(t.is_fraud) AS fraud_rate, AVG(t.final_risk_score) AS average_risk, "
        "SUM(t.amount) AS total_amount "
        f"FROM transactions t GROUP BY name ORDER BY {order}")


def _style(fig, height=380):
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
    return fig


def breakdown_chart(df, group):
    if group == "time":
        fig = go.Figure(go.Scatter(x=df["name"], y=df["fraud_rate"], line=dict(color=RED)))
    else:
        fig = go.Figure(go.Bar(x=df["name"], y=df["fraud_rate"], marker_color=BLUE))
    fig.update_yaxes(title_text="Fraud rate %")
    return _style(fig)


def fraud_trend_chart():
    df = breakdown("time")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["name"], y=df["transactions"] - df["fraud"], name="Legitimate",
                         marker_color=BLUE))
    fig.add_trace(go.Bar(x=df["name"], y=df["fraud"], name="Fraud", marker_color=RED))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Transactions per day")
    return _style(fig)


def risk_distribution_chart():
    df = db.query_df("SELECT final_risk_score, is_fraud FROM transactions")
    fig = go.Figure()
    for value, name, color in ((0, "Legitimate", BLUE), (1, "Fraud", RED)):
        fig.add_trace(go.Histogram(x=df.loc[df["is_fraud"] == value, "final_risk_score"], name=name,
                                   marker_color=color, opacity=0.7,
                                   xbins=dict(start=0, end=1.0001, size=0.05)))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Combined risk score")
    fig.update_yaxes(title_text="Transactions (log scale)", type="log")
    return _style(fig)


def rule_performance_chart():
    df = db.query_df(
        "SELECT r.name, COUNT(*) AS hits, SUM(t.is_fraud) AS fraud FROM rule_hits h "
        "JOIN rules r USING (rule_id) JOIN transactions t USING (transaction_id) "
        "GROUP BY r.rule_id ORDER BY hits")
    df["precision"] = 100 * df["fraud"] / df["hits"]
    fig = px.bar(df, y="name", x="hits", color="precision", orientation="h",
                 color_continuous_scale="Blues", range_color=(0, 100),
                 labels={"name": "", "hits": "Transactions flagged", "precision": "Precision %"})
    return _style(fig)


def country_chart():
    return breakdown_chart(breakdown("country"), "country")
