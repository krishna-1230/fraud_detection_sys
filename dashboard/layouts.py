"""Dash components. No queries here: callers pass the data in."""
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dash_table, dcc, html

from models.features import FEATURES, LABELS
from rules.rules_engine import CATEGORY_OPS, MAX_CONDITIONS, NUMERIC_OPS, describe
from utils.data_utils import ALERT_STATUSES, BLUE, RED, RESOLUTIONS

TABS = [("Overview", "tab-overview"), ("Transactions", "tab-transactions"),
        ("Alerts", "tab-alerts"), ("Rules", "tab-rules"), ("Analytics", "tab-analytics")]
OPERATORS = list(dict.fromkeys([*NUMERIC_OPS, *CATEGORY_OPS]))


def label(text):
    return text.replace("_", " ").capitalize()


def card(title, body, className="shadow-sm mb-4"):
    return dbc.Card([dbc.CardHeader(title), dbc.CardBody(body)], className=className)


def message(text, color="success"):
    return dbc.Alert(text, color=color, className="py-2 mt-2 mb-0")


def muted(text):
    return html.P(text, className="text-muted mb-0")


def simple_table(headers, rows):
    return dbc.Table(
        [html.Thead(html.Tr([html.Th(h) for h in headers])),
         html.Tbody([html.Tr([html.Td(cell) for cell in row]) for row in rows])],
        bordered=True, hover=True, responsive=True, size="sm", className="mb-0")


def data_table(table_id, columns, records, selectable=True):
    return dash_table.DataTable(
        id=table_id,
        columns=[{"name": name, "id": key} for key, name in columns],
        data=records, page_size=10,
        row_selectable="single" if selectable else False, selected_rows=[],
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "5px", "minWidth": "80px"},
        style_header={"backgroundColor": "#f8f9fa", "fontWeight": "bold"})


def summary_cards(s):
    items = [("Transactions", f"{s['total']:,.0f}"),
             ("Fraud (synthetic label)", f"{s['fraud']:,.0f} ({100 * s['fraud'] / s['total']:.2f}%)"),
             ("Alerts not closed", f"{s['open_alerts']:,.0f} of {s['alerts']:,.0f}"),
             ("Reviewed", f"{s['reviewed']:,.0f}"),
             ("Average amount", f"${s['average_amount']:,.2f}")]
    return dbc.Row([dbc.Col(dbc.Card(dbc.CardBody(
        [html.H4(value, className="mb-0"), muted(name)]), className="shadow-sm mb-3 text-center"))
        for name, value in items])


def layout(summary):
    return dbc.Container([
        html.H1("Fraud Detection", className="text-primary mt-3"),
        muted("Analyst dashboard on synthetic data. No real customers or transactions."),
        html.Div(summary_cards(summary), id="summary-cards", className="mt-3"),
        dbc.Tabs([dbc.Tab(label=name, tab_id=tab) for name, tab in TABS],
                 id="dashboard-tabs", active_tab="tab-overview"),
        html.Div(id="tab-content", className="py-4"),
        dcc.Store(id="current-transaction-id"),
        dcc.Store(id="current-alert-id"),
        # Bumped after every write so that cards and tables reload.
        dcc.Store(id="data-version", data=0),
    ], fluid=True)


def overview_tab(figures):
    titles = ["Transactions per day", "Risk score distribution", "Rule hits and precision",
              "Fraud rate by country"]
    widths = [12, 6, 6, 12]
    return dbc.Row([
        dbc.Col(card(title, dcc.Graph(figure=figure, config={"displayModeBar": False})), lg=width)
        for title, figure, width in zip(titles, figures, widths)])


def transactions_tab():
    filters = dbc.Row([
        dbc.Col([html.Label("Transaction ID"), dbc.Input(id="transaction-id-input")], lg=3),
        dbc.Col([html.Label("User ID"), dbc.Input(id="user-id-input")], lg=3),
        dbc.Col([html.Label("Risk score"), dcc.RangeSlider(
            id="risk-score-slider", min=0, max=1, step=0.05, value=[0.3, 1.0],
            marks={i / 5: f"{i / 5:.1f}" for i in range(6)})], lg=4),
        dbc.Col(dbc.Checklist(id="include-reviewed-checkbox", value=[], switch=True,
                              options=[{"label": "Include reviewed", "value": 1}],
                              className="mt-4"), lg=2),
        dbc.Col(dbc.Button("Search", id="search-transactions-button", className="mt-2"), width=12),
    ], className="mb-4")
    return html.Div([
        filters,
        card("Transactions, highest risk first (top 100)",
             html.Div(id="transactions-table-container")),
        card("Transaction details", [
            html.Div(id="review-message"),
            dcc.Loading(html.Div(muted("Select a transaction to see why it was scored."),
                                 id="transaction-details-container"))]),
    ])


def transactions_table(df):
    if df.empty:
        return muted("No transactions match these filters.")
    df = df.assign(amount=df["amount"].map("${:,.2f}".format),
                   final_risk_score=df["final_risk_score"].map("{:.3f}".format),
                   is_fraud=df["is_fraud"].map({0: "No", 1: "Yes"}),
                   reviewed=df["reviewed"].map({0: "No", 1: "Yes"}))
    return data_table("transactions-table", [(c, label(c)) for c in df.columns
                                             if c != "is_fraud"] + [("is_fraud", "Synthetic label")],
                      df.to_dict("records"))


def contribution_chart(explanation):
    items = explanation["items"][::-1]
    fig = go.Figure(go.Bar(
        orientation="h", x=[i["contribution"] for i in items],
        y=[f"{i['label']} = {_value(i['value'])}" for i in items],
        marker_color=[RED if i["contribution"] > 0 else BLUE for i in items]))
    fig.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Contribution to model log-odds (right = more like fraud)")
    fig.update_yaxes(automargin=True)
    return fig


def _value(value):
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def transaction_details(d, explanation, influence):
    info = [("Transaction", d["transaction_id"]), ("User", d["user_id"]), ("Time", d["timestamp"]),
            ("Amount", f"${d['amount']:,.2f}"), ("Merchant category", d["merchant_category"]),
            ("Country", f"{d['country']} (home {d['country_of_residence']})"),
            ("Device", d["device_id"]), ("IP address", d["ip_address"]),
            ("Account", f"{d['account_type']}, {d['account_age_days']} days old"),
            ("Model data period", d["split"]),
            ("Synthetic label", "fraud" if d["is_fraud"] else "legitimate"),
            ("Analyst verdict", d["analyst_verdict"] or "none"),
            ("Alert", f"#{d['alert']['alert_id']} {d['alert']['status']}" if d["alert"] else "none")]
    scores = [("Model (boosted trees)", f"{d['ml_score']:.3f}"),
              ("Rules", f"{d['rule_score']:.3f}"),
              ("Combined", html.Strong(f"{d['final_risk_score']:.3f}"))]
    rules = simple_table(["Rule that fired", "Why", "Weight"],
                         [(r["name"], r["description"], f"{r['risk_weight']:.2f}")
                          for r in d["rules"]]) if d["rules"] else muted("No active rule fired.")
    history = simple_table(
        ["Transaction", "Time", "Amount", "Category", "Country", "Risk"],
        [(dbc.Button(h["transaction_id"], color="link", size="sm", className="p-0",
                     id={"type": "history-link", "index": h["transaction_id"]}),
          h["timestamp"], f"${h['amount']:,.2f}", h["merchant_category"], h["country"],
          f"{h['final_risk_score']:.3f}") for h in d["history"]]
    ) if d["history"] else muted("No earlier transactions for this user.")
    note = (" This transaction was in the training period, so the model score is optimistic."
            if d["split"] == "train" else "")
    return html.Div([
        dbc.Row([
            dbc.Col([html.H5("Transaction"), simple_table(["Field", "Value"], info)], lg=6),
            dbc.Col([
                html.H5("Risk"), simple_table(["Score", "Value"], scores),
                muted(f"Rules = 1 - product of (1 - weight). Combined = 1 - (1 - model) x "
                      f"(1 - {influence} x rules).{note}"),
                html.H5("Rules", className="mt-3"), rules,
            ], lg=6),
        ]),
        html.H5("What moved the model score", className="mt-3"),
        muted(f"Exact Shapley values. Baseline {explanation['base']:+.2f} plus the bars equals "
              f"this transaction's log-odds {explanation['log_odds']:+.2f}."),
        dcc.Graph(figure=contribution_chart(explanation), config={"displayModeBar": False}),
        html.H5("Review"),
        dbc.Textarea(id="review-notes", value=d["review_notes"] or "", placeholder="Review notes",
                     className="mb-2"),
        dbc.Button("Save and mark reviewed", id="mark-reviewed-button", className="me-2"),
        dbc.Button("Confirm fraud", id="confirm-fraud-button", color="danger", className="me-2"),
        dbc.Button("Mark legitimate", id="mark-legitimate-button", color="success"),
        html.H5("Earlier transactions by this user", className="mt-4"), history,
    ])


def alerts_tab(rules):
    filters = dbc.Row([
        dbc.Col([html.Label("Status"), dbc.Select(
            id="alert-status-dropdown", value="open",
            options=[{"label": label(s), "value": s} for s in ["all", *ALERT_STATUSES]])], lg=3),
        dbc.Col([html.Label("Rule"), dbc.Select(
            id="alert-rule-dropdown", value="all",
            options=[{"label": "All", "value": "all"}]
            + [{"label": r["name"], "value": str(r["rule_id"])} for r in rules])], lg=3),
        dbc.Col([html.Label("Minimum risk score"), dcc.Slider(
            id="alert-risk-slider", min=0, max=1, step=0.05, value=0,
            marks={i / 5: f"{i / 5:.1f}" for i in range(6)})], lg=4),
        dbc.Col(dbc.Button("Search", id="search-alerts-button", className="mt-4 w-100"), lg=2),
    ], className="mb-4")
    return html.Div([
        filters,
        card("Alerts, highest risk first (top 100)", html.Div(id="alerts-table-container")),
        card("Alert details", [
            html.Div(id="alert-message"),
            html.Div(muted("Select an alert to work on it."), id="alert-details-container")]),
    ])


def alerts_table(df):
    if df.empty:
        return muted("No alerts match these filters.")
    df = df.assign(amount=df["amount"].map("${:,.2f}".format),
                   risk_score=df["risk_score"].map("{:.3f}".format),
                   rules=df["rules"].fillna("(model only)"),
                   resolution=df["resolution"].fillna(""))
    return data_table("alerts-table", [(c, label(c)) for c in df.columns], df.to_dict("records"))


def alert_details(alert):
    return html.Div([
        html.H5(f"Alert #{alert['alert_id']} on {alert['transaction_id']}"),
        dbc.Button("Open transaction and explanation", id="open-alert-transaction", color="link",
                   className="p-0 mb-3"),
        dbc.Row([
            dbc.Col([html.Label("Status"), dbc.Select(
                id="alert-new-status", value=alert["status"],
                options=[{"label": label(s), "value": s} for s in ALERT_STATUSES])], md=6),
            dbc.Col([html.Label("Resolution (needed to close)"), dbc.Select(
                id="alert-resolution", value=alert["resolution"] or "",
                options=[{"label": "None", "value": ""}]
                + [{"label": label(r), "value": r} for r in RESOLUTIONS])], md=6),
        ]),
        dbc.Textarea(id="alert-notes", value=alert["notes"] or "", placeholder="Notes",
                     className="my-2"),
        dbc.Button("Save alert", id="save-alert-button"),
    ])


def rules_tab(rules):
    return html.Div([
        card("Rules (test-period precision and recall)", [
            html.Div(rules_table(rules), id="rules-table-container")]),
        card("Rule editor", rule_editor(rules)),
        card("Suggested rules", [
            muted("Shallow decision trees fitted on the training period, filtered on the "
                  "validation period, measured on the test period. Accepting one adds it as a rule."),
            dbc.Button("Suggest rules", id="suggest-rules-button", className="my-2"),
            html.Div(id="suggestion-message"),
            dcc.Loading(html.Div(id="suggestions-container")),
            dcc.Store(id="suggestions-store"),
        ]),
    ])


def rules_table(rules):
    return simple_table(
        ["ID", "Name", "Conditions (all must hold)", "Weight", "Active", "Source", "Hits",
         "Precision", "Recall"],
        [(r["rule_id"], r["name"], describe(r["conditions"]), f"{r['risk_weight']:.2f}",
          "yes" if r["is_active"] else "no", r["source"], f"{r['hits']:,}",
          f"{r['precision']:.2f}", f"{r['recall']:.2f}") for r in rules])


def rule_options(rules):
    return [{"label": "New rule", "value": "new"}] + [
        {"label": f"{r['rule_id']}: {r['name']}", "value": str(r["rule_id"])} for r in rules]


def rule_editor(rules):
    condition_rows = [dbc.Row([
        dbc.Col(dbc.Select(id=f"condition-field-{i}", value="", options=[
            {"label": "(unused)", "value": ""}]
            + [{"label": f"{LABELS[f]} [{f}]", "value": f} for f in FEATURES]), md=5),
        dbc.Col(dbc.Select(id=f"condition-op-{i}", value=">=",
                           options=[{"label": o, "value": o} for o in OPERATORS]), md=2),
        dbc.Col(dbc.Input(id=f"condition-value-{i}", value="",
                          placeholder="value (comma separated for 'in'; 1 = yes, 0 = no)"), md=5),
    ], className="mb-2") for i in range(MAX_CONDITIONS)]
    return html.Div([
        html.Label("Rule"),
        dbc.Select(id="rule-select", value="new", options=rule_options(rules), className="mb-2"),
        dbc.Row([
            dbc.Col(dbc.Input(id="rule-name", placeholder="Name", value=""), md=4),
            dbc.Col(dbc.Input(id="rule-description", placeholder="Description", value=""), md=4),
            dbc.Col(dbc.Input(id="rule-weight", type="number", min=0, max=1, step=0.05, value=0.5), md=2),
            dbc.Col(dbc.Checklist(id="rule-active", value=[1], switch=True,
                                  options=[{"label": "Active", "value": 1}]), md=2),
        ], className="mb-2"),
        *condition_rows,
        dbc.Button("Save rule", id="save-rule-button", color="success"),
        html.Div(id="rule-message"),
    ])


def suggestions(items):
    if not items:
        return muted("No candidate rules met the precision and support minimums.")
    return simple_table(
        ["Conditions", "Weight", "Test precision", "Test recall", "Flagged in test",
         "Flagged overall", ""],
        [(s["text"], f"{s['risk_weight']:.2f}", f"{s['precision']:.2f}", f"{s['recall']:.2f}",
          s["flagged"], s["flagged_total"],
          dbc.Button("Accept", size="sm", id={"type": "accept-rule", "index": i}))
         for i, s in enumerate(items)])


def analytics_tab(report):
    performance = simple_table(
        ["Scorer", "Average precision", "Precision", "Recall", "Flagged", "Threshold"],
        [(r["scorer"], f"{r['average_precision']:.3f}", f"{r['precision']:.3f}",
          f"{r['recall']:.3f}", r["flagged"], f"{r['threshold']:.3f}") for r in report["rows"]])
    return html.Div([
        card("Held-out performance", [
            muted(f"Test period (most recent 20%): {report['transactions']:,} synthetic "
                  f"transactions, {report['fraud']} fraud. Thresholds were chosen on the validation "
                  "period."),
            performance]),
        card("Fraud breakdown", [
            dbc.Row([
                dbc.Col(dbc.Select(id="analysis-type-dropdown", value="country", options=[
                    {"label": "By country", "value": "country"},
                    {"label": "By merchant category", "value": "merchant_category"},
                    {"label": "By amount range", "value": "amount"},
                    {"label": "By day", "value": "time"}]), md=4),
                dbc.Col(dbc.Button("Run analysis", id="run-analysis-button"), md=2),
            ], className="mb-3"),
            html.Div(muted("Choose a breakdown and run it."), id="analysis-results-container")]),
    ])


def analysis_results(df, figure):
    return html.Div([
        dcc.Graph(figure=figure, config={"displayModeBar": False}),
        simple_table(["Group", "Transactions", "Fraud", "Fraud rate %", "Average risk", "Total amount"],
                     [(r["name"], f"{r['transactions']:,}", int(r["fraud"]), f"{r['fraud_rate']:.2f}",
                       f"{r['average_risk']:.3f}", f"${r['total_amount']:,.0f}")
                      for r in df.to_dict("records")]),
    ])
