import numpy as np
import pandas as pd
import pytest

from rules.rules_engine import (combine_scores, load_rules, parse_conditions, rescore, rule_mask,
                                rule_score, save_rule)

ROWS = pd.DataFrame({"amount": [10.0, 500.0, 2000.0], "is_foreign": [0, 1, 1],
                     "merchant_category": ["grocery", "crypto", "travel"]})


def cond(field, op, value):
    return {"field": field, "op": op, "value": value}


def test_conditions_are_anded():
    assert rule_mask(ROWS, [cond("amount", ">=", 500), cond("is_foreign", "==", "1")]).tolist() == [
        False, True, True]


def test_category_operators():
    assert rule_mask(ROWS, [cond("merchant_category", "in", "crypto, travel")]).tolist() == [
        False, True, True]
    assert rule_mask(ROWS, [cond("merchant_category", "!=", "crypto")]).tolist() == [True, False, True]


@pytest.mark.parametrize("conditions", [
    [], "amount > 1",
    [cond("amount; DROP TABLE alerts", ">=", 1)],
    [cond("is_fraud", "==", 1)],                      # the label is not a usable field
    [cond("amount", "OR 1=1 --", 1)],
    [cond("amount", ">=", "1; DELETE FROM alerts")],
    [cond("amount", ">=", "nan")],
    [cond("amount", ">=", "")],
    [cond("merchant_category", ">=", "crypto")],
])
def test_bad_conditions_are_rejected(conditions):
    with pytest.raises(ValueError):
        parse_conditions(conditions)


def test_hostile_category_value_is_only_a_string(demo):
    save_rule(None, "hostile", "", [cond("merchant_category", "==", "x'; DROP TABLE alerts; --")],
              0.5, True)
    assert demo.query_df("SELECT COUNT(*) n FROM alerts").n[0] > 0


def test_score_combination():
    assert rule_score([]) == 0
    assert rule_score([0.5, 0.5]) == pytest.approx(0.75)
    assert combine_scores(0.9, 0) == pytest.approx(0.9)
    ml = np.linspace(0, 1, 11)
    assert np.all(combine_scores(ml, 0.4) >= ml)      # a fired rule never lowers risk
    assert np.all(combine_scores(ml, 1.0) <= 1)


def snapshot(db):
    return [db.query_df(f"SELECT * FROM {t} ORDER BY 1, 2").to_dict("records")
            for t in ("alerts", "rule_hits", "transactions")]


def test_rescoring_twice_changes_nothing(demo):
    before = snapshot(demo)
    for _ in range(2):
        with demo.connect() as conn:
            rescore(conn)
    assert snapshot(demo) == before


def test_stored_scores_follow_the_rules(demo):
    df = demo.query_df(
        "SELECT t.transaction_id, t.ml_score, t.rule_score, t.final_risk_score, "
        "(SELECT group_concat(r.risk_weight) FROM rule_hits h JOIN rules r USING (rule_id) "
        " WHERE h.transaction_id = t.transaction_id) weights FROM transactions t")
    expected = [rule_score([float(w) for w in str(s).split(",")] if pd.notna(s) else []) for s in df.weights]
    assert np.allclose(df.rule_score, expected)
    assert np.allclose(df.final_risk_score, combine_scores(df.ml_score, df.rule_score))
    threshold = float(demo.get_meta("alert_threshold"))
    alerted = set(demo.query_df("SELECT transaction_id FROM alerts").transaction_id)
    assert alerted == set(df.transaction_id[df.final_risk_score >= threshold])


def test_toggling_a_rule_rescores_and_keeps_worked_alerts(demo):
    with demo.connect() as conn:
        rules = load_rules(conn)
    before = demo.query_df("SELECT * FROM rule_hits")
    worked = demo.query_df("SELECT alert_id FROM alerts LIMIT 1").alert_id[0]
    with demo.connect() as conn:
        conn.execute("UPDATE alerts SET status='closed', notes='kept' WHERE alert_id=?", (int(worked),))
    for rule in rules:
        save_rule(rule["rule_id"], rule["name"], rule["description"], rule["conditions"],
                  rule["risk_weight"], False)
    assert demo.query_df("SELECT COUNT(*) n FROM rule_hits").n[0] == 0 < len(before)
    kept = demo.query_df("SELECT * FROM alerts WHERE alert_id = ?", (int(worked),))
    assert kept.status.tolist() == ["closed"]
