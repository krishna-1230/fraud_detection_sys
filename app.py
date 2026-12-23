"""Dash application. Callbacks are plain functions so that tests can call them directly."""
import argparse
import os

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, ctx, html, no_update

import config
from dashboard import layouts as ui
from rules.rules_engine import MAX_CONDITIONS, load_rules, save_rule
from rules.suggest import suggest_rules
from scripts.setup_database import build, evaluate, is_built
from utils import data_utils as data
from utils import db

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                suppress_callback_exceptions=True, title="Fraud Detection")
server = app.server

CONDITION_OUTPUTS = [Output(f"condition-{part}-{i}", "value")
                     for i in range(MAX_CONDITIONS) for part in ("field", "op", "value")]
CONDITION_STATES = [State(o.component_id, "value") for o in CONDITION_OUTPUTS]


def serve_layout():
    try:
        return ui.layout(data.get_summary())
    except Exception as error:  # a missing or damaged build should be readable in the browser
        server.logger.exception("Could not read the database")
        return dbc.Container(ui.message(
            f"Could not read the data ({error}). Run: python run.py --rebuild", "danger"))


app.layout = serve_layout


def _current_rules():
    with db.connect() as conn:
        return load_rules(conn)


# --- page -------------------------------------------------------------------

@app.callback(Output("summary-cards", "children"), Input("data-version", "data"))
def refresh_summary(_version):
    return ui.summary_cards(data.get_summary())


@app.callback(Output("tab-content", "children"), Input("dashboard-tabs", "active_tab"))
def render_tab(tab):
    if tab == "tab-overview":
        return ui.overview_tab([data.fraud_trend_chart(), data.risk_distribution_chart(),
                                data.rule_performance_chart(), data.country_chart()])
    if tab == "tab-transactions":
        return ui.transactions_tab()
    if tab == "tab-alerts":
        return ui.alerts_tab(_current_rules())
    if tab == "tab-rules":
        return ui.rules_tab(data.rules_table())
    if tab == "tab-analytics":
        return ui.analytics_tab(evaluate())
    return html.P("Unknown tab.")


# --- transactions -------------------------------------------------------------

@app.callback(
    Output("transactions-table-container", "children"),
    Input("search-transactions-button", "n_clicks"), Input("data-version", "data"),
    State("transaction-id-input", "value"), State("user-id-input", "value"),
    State("risk-score-slider", "value"), State("include-reviewed-checkbox", "value"))
def update_transactions_table(_clicks, _version, transaction_id, user_id, risk_range, reviewed):
    return ui.transactions_table(data.search_transactions(
        transaction_id, user_id, risk_range, 1 in (reviewed or [])))


@app.callback(
    Output("current-transaction-id", "data"),
    Input("transactions-table", "selected_rows"), State("transactions-table", "data"),
    prevent_initial_call=True)
def select_transaction(selected, rows):
    if selected and rows:
        return rows[selected[0]]["transaction_id"]
    return no_update


@app.callback(
    Output("current-transaction-id", "data", allow_duplicate=True),
    Input({"type": "history-link", "index": ALL}, "n_clicks"), prevent_initial_call=True)
def open_history_link(clicks):
    # Links that have only just been rendered also trigger this, with no clicks yet.
    if not any(clicks):
        return no_update
    return ctx.triggered_id["index"]


@app.callback(
    Output("transaction-details-container", "children"),
    Input("current-transaction-id", "data"), Input("data-version", "data"))
def show_transaction(transaction_id, _version):
    if not transaction_id:
        return no_update
    details = data.get_transaction(transaction_id)
    if details is None:
        return ui.message(f"Transaction {transaction_id} was not found.", "warning")
    try:
        explanation = data.explain_transaction(transaction_id)
    except (FileNotFoundError, RuntimeError) as error:
        return ui.message(str(error), "danger")
    return ui.transaction_details(details, explanation, config.RULE_INFLUENCE)


def save_review(action, transaction_id, notes, version):
    verdict = {"confirm-fraud-button": "fraud", "mark-legitimate-button": "legitimate"}.get(action)
    try:
        data.review_transaction(transaction_id, notes, verdict)
    except ValueError as error:
        return ui.message(str(error), "danger"), no_update
    return ui.message(f"Saved review of {transaction_id}."), (version or 0) + 1


@app.callback(
    Output("review-message", "children"), Output("data-version", "data"),
    Input("mark-reviewed-button", "n_clicks"), Input("confirm-fraud-button", "n_clicks"),
    Input("mark-legitimate-button", "n_clicks"),
    State("current-transaction-id", "data"), State("review-notes", "value"),
    State("data-version", "data"), prevent_initial_call=True)
def on_review(reviewed, fraud, legitimate, transaction_id, notes, version):
    if not (reviewed or fraud or legitimate):
        return no_update, no_update
    return save_review(ctx.triggered_id, transaction_id, notes, version)


# --- alerts ---------------------------------------------------------------------

@app.callback(
    Output("alerts-table-container", "children"),
    Input("search-alerts-button", "n_clicks"), Input("data-version", "data"),
    State("alert-status-dropdown", "value"), State("alert-rule-dropdown", "value"),
    State("alert-risk-slider", "value"))
def update_alerts_table(_clicks, _version, status, rule_id, min_risk):
    return ui.alerts_table(data.search_alerts(status, rule_id, min_risk))


@app.callback(
    Output("current-alert-id", "data"),
    Input("alerts-table", "selected_rows"), State("alerts-table", "data"),
    prevent_initial_call=True)
def select_alert(selected, rows):
    if selected and rows:
        return rows[selected[0]]["alert_id"]
    return no_update


@app.callback(Output("alert-details-container", "children"), Input("current-alert-id", "data"),
              Input("data-version", "data"))
def show_alert(alert_id, _version):
    if not alert_id:
        return no_update
    alert = data.get_alert(alert_id)
    return ui.alert_details(alert) if alert else ui.muted("That alert no longer exists.")


@app.callback(
    Output("alert-message", "children"),
    Output("data-version", "data", allow_duplicate=True),
    Input("save-alert-button", "n_clicks"),
    State("current-alert-id", "data"), State("alert-new-status", "value"),
    State("alert-resolution", "value"), State("alert-notes", "value"),
    State("data-version", "data"), prevent_initial_call=True)
def save_alert(clicks, alert_id, status, resolution, notes, version):
    if not clicks:
        return no_update, no_update
    try:
        data.update_alert(alert_id, status, resolution, notes)
    except ValueError as error:
        return ui.message(str(error), "danger"), no_update
    return ui.message(f"Alert #{alert_id} saved."), (version or 0) + 1


@app.callback(
    Output("dashboard-tabs", "active_tab"),
    Output("current-transaction-id", "data", allow_duplicate=True),
    Input("open-alert-transaction", "n_clicks"), State("current-alert-id", "data"),
    prevent_initial_call=True)
def open_alert_transaction(clicks, alert_id):
    alert = data.get_alert(alert_id) if clicks and alert_id else None
    if not alert:
        return no_update, no_update
    return "tab-transactions", alert["transaction_id"]


# --- rules ------------------------------------------------------------------------

@app.callback(
    Output("rule-name", "value"), Output("rule-description", "value"),
    Output("rule-weight", "value"), Output("rule-active", "value"), *CONDITION_OUTPUTS,
    Input("rule-select", "value"), prevent_initial_call=True)
def load_rule_into_editor(selected):
    rule = next((r for r in _current_rules() if str(r["rule_id"]) == selected), None)
    if rule is None:
        rule = {"name": "", "description": "", "risk_weight": 0.5, "is_active": 1, "conditions": []}
    fields = []
    for i in range(MAX_CONDITIONS):
        if i < len(rule["conditions"]):
            c = rule["conditions"][i]
            value = ", ".join(c["value"]) if isinstance(c["value"], list) else str(c["value"])
            fields += [c["field"], c["op"], value]
        else:
            fields += ["", ">=", ""]
    return [rule["name"], rule["description"], rule["risk_weight"],
            [1] if rule["is_active"] else [], *fields]


@app.callback(
    Output("rule-message", "children"), Output("rules-table-container", "children"),
    Output("rule-select", "options"), Output("rule-select", "value"),
    Output("data-version", "data", allow_duplicate=True),
    Input("save-rule-button", "n_clicks"),
    State("rule-select", "value"), State("rule-name", "value"),
    State("rule-description", "value"), State("rule-weight", "value"),
    State("rule-active", "value"), State("data-version", "data"), *CONDITION_STATES,
    prevent_initial_call=True)
def on_save_rule(clicks, selected, name, description, weight, active, version, *fields):
    if not clicks:
        return (no_update,) * 5
    conditions = [{"field": f, "op": op, "value": value}
                  for f, op, value in zip(fields[0::3], fields[1::3], fields[2::3]) if f]
    rule_id = None if selected == "new" else int(selected)
    try:
        rule_id = save_rule(rule_id, name, description, conditions, weight, 1 in (active or []))
    except ValueError as error:
        return ui.message(str(error), "danger"), no_update, no_update, no_update, no_update
    rules = data.rules_table()
    return (ui.message(f"Saved rule {rule_id}. All transactions were rescored."),
            ui.rules_table(rules), ui.rule_options(rules), str(rule_id), (version or 0) + 1)


@app.callback(
    Output("suggestions-container", "children"), Output("suggestions-store", "data"),
    Input("suggest-rules-button", "n_clicks"), prevent_initial_call=True)
def on_suggest(clicks):
    if not clicks:
        return no_update, no_update
    items = suggest_rules()
    return ui.suggestions(items), items


def accept_suggestion(suggestion):
    """Add a mined rule to the rules table and return its id."""
    name = f"Suggested: {suggestion['text']}"
    return save_rule(None, name, suggestion["text"], suggestion["conditions"],
                     suggestion["risk_weight"], True, source="suggested")


@app.callback(
    Output("suggestion-message", "children"),
    Output("rules-table-container", "children", allow_duplicate=True),
    Output("rule-select", "options", allow_duplicate=True),
    Output("data-version", "data", allow_duplicate=True),
    Input({"type": "accept-rule", "index": ALL}, "n_clicks"),
    State("suggestions-store", "data"), State("data-version", "data"), prevent_initial_call=True)
def on_accept(clicks, items, version):
    if not any(clicks):
        return (no_update,) * 4
    try:
        rule_id = accept_suggestion(items[ctx.triggered_id["index"]])
    except ValueError as error:
        return ui.message(str(error), "warning"), no_update, no_update, no_update
    rules = data.rules_table()
    return (ui.message(f"Added as rule {rule_id} and rescored."), ui.rules_table(rules),
            ui.rule_options(rules), (version or 0) + 1)


# --- analytics -------------------------------------------------------------------

@app.callback(
    Output("analysis-results-container", "children"),
    Input("run-analysis-button", "n_clicks"), State("analysis-type-dropdown", "value"),
    prevent_initial_call=True)
def run_analysis(clicks, group):
    if not clicks:
        return no_update
    try:
        df = data.breakdown(group)
    except ValueError as error:
        return ui.message(str(error), "warning")
    return ui.analysis_results(df, data.breakdown_chart(df, group))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fraud detection dashboard (synthetic data)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8050)))
    parser.add_argument("--rebuild", action="store_true",
                        help="regenerate data and model; discards reviews and rule changes")
    args = parser.parse_args(argv)
    if args.rebuild or not is_built():
        build()
    # Loopback only: there is no authentication.
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
