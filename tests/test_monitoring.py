"""Tests for the monitoring functions. No data file needed for these.

    python -m unittest discover tests -v
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import monitoring as m
from monitoring_report import decide


class TestPSI(unittest.TestCase):
    def test_same_sample_is_zero(self):
        x = pd.Series(np.random.default_rng(0).normal(size=5000))
        self.assertAlmostEqual(m.psi(x, x), 0, places=9)

    def test_matches_a_hand_calculation(self):
        # Reference 50/50, current 80/20:
        # (0.8-0.5)ln(0.8/0.5) + (0.2-0.5)ln(0.2/0.5) = 0.4159
        ref, cur = pd.Series(["a"] * 50 + ["b"] * 50), pd.Series(["a"] * 80 + ["b"] * 20)
        self.assertAlmostEqual(m.psi(ref, cur), 0.41589, places=4)

    def test_two_value_number_is_not_ignored(self):
        # Decile edges would put 36 and 60 in one bin and report 0
        ref, cur = pd.Series([36] * 50 + [60] * 50), pd.Series([36] * 80 + [60] * 20)
        self.assertAlmostEqual(m.psi(ref, cur), 0.41589, places=4)

    def test_missing_values_count_only_when_asked(self):
        ref = pd.Series(list(range(100)), dtype=float)
        cur = pd.Series(list(range(100)) + [np.nan] * 100)
        self.assertGreater(m.psi(ref, cur), 0.25)
        self.assertAlmostEqual(m.psi(ref, cur, include_missing=False), 0, places=9)

    def test_new_category_raises_psi(self):
        self.assertGreater(m.psi(pd.Series(["a", "b"] * 50), pd.Series(["a", "new"] * 50)), 0.25)

    def test_values_outside_the_reference_range_are_counted(self):
        ref = pd.Series(np.arange(1000.0))
        self.assertGreater(m.psi(ref, ref + 5000), 0.25)

    def test_deciles_come_from_the_reference(self):
        # Lower half of the reference: 5 bins at 20%, 5 empty bins at the 0.0001 floor
        ref = pd.Series(np.arange(1000.0))
        expected = 5 * (0.2 - 0.1) * np.log(2) + 5 * (0.0001 - 0.1) * np.log(0.0001 / 0.1)
        self.assertAlmostEqual(m.psi(ref, ref[:500]), expected, places=3)

    def test_one_dominant_value_is_not_ignored(self):
        ref = pd.Series([0.0] * 950 + list(range(1, 51)))
        cur = pd.Series([0.0] * 500 + list(range(1, 51)) * 10)
        self.assertGreater(m.psi(ref, cur), 0.25)
        self.assertGreater(m.psi(-ref, -cur), 0.25)

    def test_shares_add_up_to_one(self):
        x = pd.Series([1.0, 2, 3, np.nan, 99])
        self.assertAlmostEqual(m._shares(x, np.array([-np.inf, 2, np.inf])).sum(), 1)
        self.assertAlmostEqual(m._shares(x, [1.0, 2.0]).sum(), 1)


class TestGini(unittest.TestCase):
    def test_known_values(self):
        y = [0, 0, 1, 1]
        self.assertEqual(m.gini(y, [1, 2, 3, 4]), 1)
        self.assertEqual(m.gini(y, [4, 3, 2, 1]), -1)
        self.assertEqual(m.gini(y, [1, 1, 1, 1]), 0)

    def test_interval_agrees_with_bootstrap(self):
        rng = np.random.default_rng(1)
        y = (rng.random(3000) < 0.2).astype(int)
        s = np.round(rng.normal(size=3000) + y, 1)            # rounded so there are ties
        low, high = m.gini_interval(y, s)
        draws = [m.gini(y[i], s[i]) for i in (rng.integers(0, 3000, 3000) for _ in range(400))]
        self.assertAlmostEqual((low + high) / 2, m.gini(y, s), places=6)
        self.assertAlmostEqual(low, np.percentile(draws, 2.5), delta=0.02)
        self.assertAlmostEqual(high, np.percentile(draws, 97.5), delta=0.02)


class TestStatus(unittest.TestCase):
    def test_limits(self):
        self.assertEqual([m.psi_status(v) for v in (0.09, 0.10, 0.25, 0.26)], ["GREEN", "AMBER", "AMBER", "RED"])
        self.assertEqual([m.gini_status(v, 0.40) for v in (0.45, 0.35, 0.30)], ["GREEN", "AMBER", "RED"])
        self.assertEqual([m.calibration_status(v) for v in (1.05, 1.2, 0.8, 1.3)], ["GREEN", "AMBER", "AMBER", "RED"])

    def test_just_inside_and_outside_the_limits(self):
        self.assertEqual([m.gini_status(v, 0.40) for v in (0.37, 0.36, 0.31)], ["GREEN", "AMBER", "RED"])
        self.assertEqual(m.calibration_status(1.12), "AMBER")

    def test_no_verdict_without_enough_data(self):
        self.assertEqual(m.gini_status(0.10, 0.40, defaults=4), "TOO FEW")
        self.assertEqual(m.psi_status(float("nan")), "NO DATA")
        self.assertEqual(m.gini_status(0.10, 0.0), "NO DATA")


class TestCalibration(unittest.TestCase):
    def test_shift_hits_the_target_and_keeps_the_ranking(self):
        p = np.random.default_rng(2).uniform(0.02, 0.5, 1000)
        moved = m.shift_log_odds(p, m.calibration_shift(p, 0.35))
        self.assertAlmostEqual(moved.mean(), 0.35, places=6)
        self.assertTrue((np.argsort(p) == np.argsort(moved)).all())


class TestPreparation(unittest.TestCase):
    def raw(self, **changes):
        row = {"id": 1, "loan_amnt": 10000, "funded_amnt": 10000, "term": " 36 months", "int_rate": 12.0,
               "installment": 332.14, "grade": "B", "emp_length": "10+ years", "home_ownership": "RENT",
               "annual_inc": 50000.0, "issue_d": 41852, "loan_status": "Fully Paid", "purpose": "car", "dti": 10.0,
               "fico_range_low": 700, "fico_range_high": 704, "open_acc": 5, "pub_rec": 0, "revol_util": 30.0,
               "mort_acc": 1.0, "total_pymnt": 11000.0, "last_pymnt_d": 42948}     # 1 Aug 2014, 1 Aug 2017
        return {**row, **changes}

    def test_dates_and_maturity(self):
        df = m.prepare(pd.DataFrame([self.raw(), self.raw(id=2, issue_d=41883),
                                     self.raw(id=3, term=" 60 months"), self.raw(id=4, last_pymnt_d=43009)]))
        self.assertEqual(str(df["issue_date"].iloc[0].date()), "2014-08-01")
        # File ends Oct 2017. A 36-month loan from Aug 2014 plus the 2-month buffer is
        # just inside; one from Sep 2014 is not
        self.assertEqual(df["mature"].tolist(), [True, False, False, True])

    def test_target_and_unusable_loans(self):
        df = m.prepare(pd.DataFrame([
            self.raw(emp_length="< 1 year"), self.raw(loan_status="Charged Off"), self.raw(loan_status="Current"),
            self.raw(term=" 48 months"), self.raw(term=None), self.raw(issue_d="unknown")]))
        self.assertEqual(df["target"].tolist(), [0, 1])
        self.assertEqual(df["emp_years"].iloc[0], 0)

    def test_quality_rules_catch_bad_rows(self):
        bad = self.raw(annual_inc=0, dti=150, mort_acc=None, installment=500, funded_amnt=9000)
        dq = m.data_quality(pd.DataFrame([self.raw(), bad])).set_index(["check", "column"])["failed"]
        self.assertEqual(dq["Uniqueness", "id"], 1)
        for key in [("Validity", "annual_inc"), ("Validity", "dti"), ("Completeness", "mort_acc"),
                    ("Consistency", "installment"), ("Consistency", "funded_amnt")]:
            self.assertEqual(dq[key], 1, key)
        self.assertEqual(dq["Validity", "fico_range_low"], 0)

    def test_quality_rules_catch_impossible_values(self):
        dq = m.data_quality(pd.DataFrame([self.raw(fico_range_low=900, term=" 48 months", issue_d="unknown")]))
        dq = dq.set_index(["check", "column"])
        for column in ("fico_range_low", "term", "issue_d"):
            self.assertEqual(dq.loc[("Validity", column), "failed"], 1, column)
        self.assertEqual(dq.loc[("Validity", "term"), "treatment"], "Drop row")

    def test_installment_formula(self):
        self.assertAlmostEqual(m.expected_installment(10000, 12, 36), 332.14, places=2)


class TestTables(unittest.TestCase):
    """The tables use the right loans, the right columns and the right direction."""

    def loans(self, year, bad, p, n=1000, mature=True, term=36):
        return pd.DataFrame({
            "target": [1] * int(n * bad) + [0] * (n - int(n * bad)), "pd": p, "year": year, "mature": mature,
            "term_months": term, "issue_date": pd.Timestamp(f"{year}-01-01"),
            "last_payment_date": pd.Timestamp(f"{year}-06-01")})

    def test_performance_compares_with_the_benchmark(self):
        p = np.linspace(0.05, 0.35, 1000)
        bench, later = self.loans(2014, 0.2, p), self.loans(2015, 0.4, p ** 2)
        row = m.performance_table(bench, later, {"x": "pd"}, "year").iloc[1]
        self.assertEqual(row["score_psi"], round(m.psi(bench["pd"], later["pd"]), 4))
        self.assertAlmostEqual(row["actual_to_predicted"], 0.4 / later["pd"].mean(), places=3)

    def test_fair_sample_leaves_out_young_and_long_loans(self):
        later = pd.concat([self.loans(2015, 0.2, 0.2), self.loans(2015, 0.5, 0.2, mature=False),
                           self.loans(2015, 0.5, 0.2, term=60)])
        table = m.like_for_like(self.loans(2014, 0.2, 0.2), later, {"x": "pd"})
        self.assertEqual(table["loans"].tolist(), [1000, 1000])
        self.assertEqual(table["actual_pct"].tolist(), [20.0, 20.0])

    def test_recalibration_learns_from_the_first_group_only(self):
        table = m.recalibration_test(self.loans(2015, 0.3, 0.2), self.loans(2016, 0.1, 0.2), {"x": "pd"})
        self.assertEqual(table["predicted_after_pct"][0], 30.0)

    def test_score_is_the_probability_of_default(self):
        class Model:
            def predict_proba(self, X):
                return np.tile([0.9, 0.1], (len(X), 1))
        self.assertEqual(m.score(Model(), pd.DataFrame([dict.fromkeys(m.FEATURES, 1)]))[0], 0.1)

    def test_retraining_never_sees_the_test_year(self):
        seen = []

        class Model:
            def fit(self, X, y):
                seen.append((X["loan_amnt"].min(), X["loan_amnt"].max(), len(X)))
                return self

            def predict_proba(self, X):
                return np.full((len(X), 2), 0.5)
        df = pd.concat([self.loans(y, 0.3, 0.2) for y in (2014, 2015, 2016)])
        df.loc[df["year"] == 2014, "last_payment_date"] = pd.Timestamp("2016-02-01")   # ends after the review date
        for f in m.FEATURES:
            df[f] = df["year"]
        with mock.patch.object(m, "build_models", lambda: {"x": Model()}):
            m.retraining_test(df, {"x": "pd"}, [2016])
        self.assertEqual(seen, [(2015, 2015, 1000), (2014, 2015, 2000)])               # known, then all

    def test_default_is_known_five_months_after_the_last_payment(self):
        df = pd.DataFrame({"target": [0, 1, 1], "issue_date": pd.Timestamp("2015-01-01"),
                           "last_payment_date": pd.to_datetime(["2015-11-01", "2015-11-01", "2015-06-01"])})
        self.assertEqual(m.outcome_known(df, "2016-01-01").tolist(), [True, False, True])


class TestDecision(unittest.TestCase):
    """The written recommendation follows the traffic lights."""

    def decide(self, gini="GREEN", psi="GREEN", fair_gini="GREEN", calibration="GREEN", ratio=1.0):
        perf = pd.DataFrame({"period": ["Benchmark", "2015"], "gini_status": ["GREEN", gini], "psi_status": ["GREEN", psi]})
        fair = pd.DataFrame({"period": ["Benchmark", "2015"], "gini_status": ["GREEN", fair_gini],
                             "calibration_status": ["GREEN", calibration], "actual_to_predicted": [1.0, ratio]})
        return decide({"performance_year": perf, "like_for_like": fair})

    def test_actions(self):
        self.assertEqual(self.decide()[0], "Keep monitoring")
        self.assertIn("review sooner", self.decide(gini="AMBER")[0])
        for light in ("gini", "psi", "fair_gini"):
            self.assertEqual(self.decide(**{light: "RED"}, calibration="RED", ratio=1.3)[0], "Rebuild the model")
        self.assertIn("too few", self.decide(calibration="RED", ratio=1.3)[1])
        self.assertIn("too many", self.decide(calibration="AMBER", ratio=0.8)[1])


if __name__ == "__main__":
    unittest.main()
