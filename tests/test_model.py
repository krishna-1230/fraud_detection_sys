import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from models.explain import shapley_values
from models.features import FEATURES, build_features
from rules.rules_engine import load_features, load_rules, precision_recall, rule_mask
from rules.suggest import mine_rules
from scripts.generate_data import generate
from scripts.setup_database import evaluate
from utils import data_utils


def test_shapley_matches_the_closed_form_for_a_linear_model():
    rng = np.random.default_rng(0)
    weights, background = rng.normal(size=5), rng.normal(size=(40, 5))
    x = rng.normal(size=5)
    base, phi = shapley_values(lambda m: m @ weights, x, background)
    assert base == pytest.approx(background.mean(axis=0) @ weights)
    assert np.allclose(phi, weights * (x - background.mean(axis=0)))


def test_explanations_add_up_to_the_model_output(demo):
    ids = demo.query_df("SELECT transaction_id, ml_score FROM transactions "
                        "ORDER BY ml_score DESC LIMIT 3")
    for tid, ml_score in ids.itertuples(index=False):
        e = data_utils.explain_transaction(tid)
        total = e["base"] + sum(i["contribution"] for i in e["items"])
        assert total == pytest.approx(e["log_odds"], abs=1e-9)
        assert 1 / (1 + np.exp(-total)) == pytest.approx(ml_score)
        assert {i["feature"] for i in e["items"]} == set(FEATURES)


def test_features_ignore_the_future():
    tx, users = generate(num_users=50, num_transactions=600)
    early = build_features(tx.iloc[:300], users).set_index("transaction_id")
    full = build_features(tx, users).set_index("transaction_id")
    assert full.loc[early.index].equals(early)


def test_no_single_column_gives_the_label_away():
    tx, users = generate(num_users=300, num_transactions=6000)
    features = build_features(tx, users).set_index("transaction_id")
    labels = tx.set_index("transaction_id").loc[features.index, "is_fraud"]
    for name in ["is_foreign", "is_new_device", "is_public_ip"]:
        assert precision_recall(features[name] == 1, labels)["precision"] < 0.7, name
    ids_of_fraud = np.flatnonzero(tx.is_fraud)
    assert ids_of_fraud.min() < len(tx) * 0.2          # ids are not grouped by label


def test_split_is_by_time(demo):
    spans = demo.query_df("SELECT split, MIN(timestamp) lo, MAX(timestamp) hi FROM transactions "
                          "GROUP BY split").set_index("split")
    assert spans.hi["train"] <= spans.lo["validation"]
    assert spans.hi["validation"] <= spans.lo["test"]


def test_the_model_detects_fraud_on_later_data(demo):
    """The central claim: on unseen, later transactions the scores find fraud."""
    report = evaluate()
    base_rate = report["fraud"] / report["transactions"]
    rows = {r["scorer"]: r for r in report["rows"]}
    assert rows["Combined"]["average_precision"] > 10 * base_rate
    assert rows["Boosted trees"]["average_precision"] > rows["Rules"]["average_precision"]

    test = demo.query_df("SELECT is_fraud, ml_score FROM transactions WHERE split='test'")
    shuffled = np.random.default_rng(0).permutation(test.ml_score)
    assert average_precision_score(test.is_fraud, shuffled) < 3 * base_rate


def test_suggested_rules_report_true_held_out_numbers(demo):
    with demo.connect() as conn:
        df, rules = load_features(conn), load_rules(conn)
    suggestions = mine_rules(df, rules)
    assert suggestions
    test = df.split == "test"
    for s in suggestions:
        mask = rule_mask(df, s["conditions"])
        expected = precision_recall(mask[test], df.is_fraud[test])
        assert (s["precision"], s["recall"], s["flagged"]) == (
            expected["precision"], expected["recall"], expected["flagged"])
        assert s["flagged_total"] == mask.sum()
        assert all(c["field"] in FEATURES for c in s["conditions"])
    assert max(s["precision"] for s in suggestions) > 10 * df.is_fraud[test].mean()


def test_suggestion_never_looks_at_test_labels(demo):
    with demo.connect() as conn:
        df = load_features(conn)
    flipped = df.copy()
    flipped.loc[flipped.split == "test", "is_fraud"] = 0
    assert [s["conditions"] for s in mine_rules(df)] == [s["conditions"] for s in mine_rules(flipped)]
