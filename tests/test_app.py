"""Callbacks are called directly, the way Dash would call them."""
import json

import pytest
from dash import no_update
from plotly.utils import PlotlyJSONEncoder

import app as dashboard
import config
from utils import data_utils


def render(component):
    return json.dumps(component, cls=PlotlyJSONEncoder)


@pytest.mark.parametrize("tab", ["overview", "transactions", "alerts", "rules", "analytics"])
def test_every_tab_renders(demo, tab):
    assert len(render(dashboard.render_tab(f"tab-{tab}"))) > 500


def test_layout_and_http_layout(demo):
    assert "summary-cards" in render(dashboard.serve_layout())
    assert dashboard.server.test_client().get("/_dash-layout").status_code == 200


def test_missing_database_gives_a_message(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_HOME", str(tmp_path))
    assert "python run.py --rebuild" in render(dashboard.serve_layout())


def test_damaged_model_gives_a_message(demo):
    config.model_path().write_bytes(b"not a model")
    tid = data_utils.search_transactions().transaction_id[0]
    assert "Rebuild" in render(dashboard.show_transaction(tid, 0))


def test_transaction_search_and_details(demo):
    table = render(dashboard.update_transactions_table(1, 0, None, None, [0.5, 1], []))
    assert "transactions-table" in table
    assert "No transactions match" in render(
        dashboard.update_transactions_table(1, 0, "nothing' OR 1=1 --", None, [0, 1], []))
    tid = data_utils.search_transactions().transaction_id[0]
    assert dashboard.select_transaction([0], [{"transaction_id": tid}]) == tid
    assert dashboard.select_transaction([], []) is no_update
    details = render(dashboard.show_transaction(tid, 0))
    for text in ("What moved the model score", "Rule that fired", "Exact Shapley"):
        assert text in details
    assert "not found" in render(dashboard.show_transaction("T-none", 0))


def test_review_is_persisted_without_touching_the_label(demo):
    row = demo.query_df("SELECT transaction_id, is_fraud FROM transactions "
                        "ORDER BY final_risk_score DESC LIMIT 1").iloc[0]
    _, version = dashboard.save_review("mark-legitimate-button", row.transaction_id, "called them", 0)
    assert version == 1
    saved = data_utils.get_transaction(row.transaction_id)
    assert (saved["reviewed"], saved["analyst_verdict"], saved["review_notes"]) == (
        1, "legitimate", "called them")
    assert saved["is_fraud"] == row.is_fraud
    assert row.transaction_id not in set(data_utils.search_transactions().transaction_id)
    assert "does not exist" in render(dashboard.save_review("x", "T-none", "", 1)[0])


def test_alert_workflow(demo):
    alert_id = int(data_utils.search_alerts().alert_id[0])
    assert dashboard.select_alert([0], [{"alert_id": alert_id}]) == alert_id
    assert "save-alert-button" in render(dashboard.show_alert(alert_id, 0))
    message, version = dashboard.save_alert(1, alert_id, "closed", "", "", 0)
    assert "Choose a resolution" in render(message) and version is no_update

    dashboard.save_alert(1, alert_id, "closed", "confirmed_fraud", "card blocked", 0)
    alert = data_utils.get_alert(alert_id)
    assert (alert["status"], alert["resolution"], alert["notes"]) == (
        "closed", "confirmed_fraud", "card blocked")
    assert data_utils.get_transaction(alert["transaction_id"])["analyst_verdict"] == "fraud"
    assert alert_id not in set(data_utils.search_alerts("open").alert_id)
    assert alert_id in set(data_utils.search_alerts("closed").alert_id)
    assert dashboard.open_alert_transaction(1, alert_id) == ("tab-transactions",
                                                             alert["transaction_id"])
    assert "alerts-table" in render(dashboard.update_alerts_table(1, 0, "all", "all", 0))


def editor(selected, name, weight, active, *conditions):
    fields = []
    for i in range(4):
        fields += conditions[i] if i < len(conditions) else ("", ">=", "")
    return dashboard.on_save_rule(1, selected, name, "", weight, active, 0, *fields)


def test_rule_editor(demo):
    message, *_ = editor("new", "Bad", 0.5, [1], ("amount", ">=", "lots"))
    assert "not a number" in render(message)
    message, table, options, selected, version = editor(
        "new", "Night spend", 0.4, [1], ("hour", "<=", "4"), ("amount", ">=", "200"))
    assert "rescored" in render(message) and "Night spend" in render(table) and version == 1
    assert dashboard.load_rule_into_editor(selected)[:4] == [
        "Night spend", "hour <= 4 AND amount >= 200", 0.4, [1]]
    assert "already exists" in render(editor("new", "Night spend", 0.4, [1], ("hour", "<=", "4"))[0])

    hits = f"SELECT COUNT(*) n FROM rule_hits WHERE rule_id = {int(selected)}"
    assert demo.query_df(hits).n[0] > 0
    editor(selected, "Night spend", 0.4, [], ("hour", "<=", "4"))
    assert demo.query_df(hits).n[0] == 0
    assert dashboard.load_rule_into_editor("new")[0] == ""

    stale = dashboard.load_rule_into_editor(selected)[1]
    fields = ["hour", "<=", "3"] + ["", ">=", ""] * 3
    dashboard.on_save_rule(1, selected, "Night spend", stale, 0.4, [1], 0, *fields)
    assert dashboard.load_rule_into_editor(selected)[1] == "hour <= 3"


def test_suggest_then_accept(demo):
    assert dashboard.on_suggest(None) == (no_update, no_update)
    panel, items = dashboard.on_suggest(1)
    assert items and "Accept" in render(panel)
    items = json.loads(json.dumps(items))             # what the browser hands back
    rule_id = dashboard.accept_suggestion(items[0])
    hits = demo.query_df("SELECT COUNT(*) n FROM rule_hits WHERE rule_id = ?", (rule_id,)).n[0]
    assert hits == items[0]["flagged_total"]
    with pytest.raises(ValueError, match="already exists"):
        dashboard.accept_suggestion(items[0])


@pytest.mark.parametrize("group", ["country", "merchant_category", "amount", "time"])
def test_analysis(demo, group):
    assert "Fraud rate %" in render(dashboard.run_analysis(1, group))


def test_analysis_rejects_unknown_group(demo):
    assert "Choose an analysis type" in render(dashboard.run_analysis(1, "x; DROP"))
