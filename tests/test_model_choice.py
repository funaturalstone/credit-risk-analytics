"""Small cases with answers worked out by hand for the rule that picks a cutoff and counts the cash."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import fair_test
import model_choice as mc


def loans(cash, amount=1000):
    return pd.DataFrame({"cash": cash, "loan_amnt": amount})


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        # Validation: the two safest loans earn 100 each, the risky ones lose. Best cutoff: 0.5
        self.val, self.val_score = loans([100, 100, -300, -300]), np.array([0.1, 0.2, 0.6, 0.8])
        # Test: the loan at 0.6 earns 500, so a cutoff picked on test loans would be 0.7
        self.test, self.test_score = loans([100, -50, 500, -300]), np.array([0.1, 0.2, 0.6, 0.8])
        self.scores = {"rule": (self.val_score, self.test_score, [0.15, 0.5, 0.7, 0.9])}

    def test_cutoff_comes_from_validation_loans_only(self):
        cuts, approved, cash = mc.evaluate(self.scores, self.val, self.test)
        self.assertEqual(cuts["rule"], 0.5)
        self.assertEqual(approved["rule"].tolist(), [True, True, False, False])

    def test_cash_is_averaged_over_every_application(self):
        cash = mc.evaluate(self.scores, self.val, self.test)[2]["rule"]
        self.assertEqual(cash.tolist(), [100, -50, 0, 0])
        self.assertEqual(cash.mean(), 12.5)

    def test_funding_cost_is_charged_on_approved_loans_only(self):
        cash = mc.evaluate(self.scores, self.val, self.test, cost=0.02)[2]["rule"]
        self.assertEqual(cash.tolist(), [80, -70, 0, 0])

    def test_lends_nothing_when_the_cost_is_too_high(self):
        cash = mc.evaluate(self.scores, self.val, self.test, cost=0.5)[2]["rule"]
        self.assertEqual(cash.tolist(), [0, 0, 0, 0])


class TestSetup(unittest.TestCase):
    def test_splits_share_no_loans(self):
        df = pd.DataFrame({"loan": range(1000), "target": [0, 0, 0, 0, 1] * 200})
        train, val, test = (set(part["loan"]) for part in mc.split(df, 1))
        self.assertEqual([len(train), len(val), len(test)], [600, 200, 200])
        self.assertFalse(train & val or train & test or val & test)

    def test_no_model_sees_the_outcome(self):
        after_the_fact = {"total_pymnt", "loan_status", "last_pymnt_d", "cash", "target", "grade"}
        for _, numeric in mc.RULES.values():
            self.assertFalse(after_the_fact & set(numeric + mc.CATEGORICAL + mc.ORDINAL))

    def test_no_lender_price_really_leaves_it_out(self):
        numeric = mc.RULES["Logistic Regression, no lender price"][1]
        self.assertFalse({"int_rate", "installment"} & set(numeric))

    def test_fair_test_uses_only_loans_with_time_to_finish(self):
        day = lambda d: (pd.Timestamp(d) - pd.Timestamp("1899-12-30")).days
        df = pd.DataFrame({"term": [0, 0, 0, 0, 1], "issue_d": [day(d) for d in
                          ("2014-12-01", "2015-01-01", "2016-01-01", "2016-02-01", "2013-01-01")]})
        load, mc.load = mc.load, lambda: df
        try:
            old, new = fair_test.fair_loans()
        finally:
            mc.load = load
        self.assertEqual((old.index.tolist(), new.index.tolist()), ([0], [1, 2]))

    def test_fico_rule_approves_high_scores(self):
        d = pd.DataFrame({"fico": [670.0, 700.0], "int_rate": [10.0, 20.0]})
        rules, mc.RULES = mc.RULES, {}
        try:
            scores = mc.risk_scores(None, d, d)
        finally:
            mc.RULES = rules
        self.assertEqual((scores["FICO score alone"][1] < -700 + 1e-9).tolist(), [False, True])
        self.assertEqual((scores["Interest rate alone"][1] < 10 + 1e-9).tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
