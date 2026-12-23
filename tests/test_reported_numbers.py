"""Checks that the published numbers are the saved results, and that the results hold together.

AI helped write the code in this project, so a result is not accepted because the code ran.
"""
import csv
import re
import unittest
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, RAW = ROOT / "docs" / "data", ROOT / "data" / "lending_club_80k.csv"
README = (ROOT / "README.md").read_text(encoding="utf-8")
PAGE = (ROOT / "docs" / "dashboard.html").read_text(encoding="utf-8")
LR, XGB, ALL, FICO = "Logistic Regression", "XGBoost", "Approve everyone", "FICO score alone"


def money(v):
    return f"-${-v:,.0f}" if round(v) < 0 else f"${v:,.0f}"


def table_rows(start):
    """Cells of the first README table after the given text."""
    lines = README.split(start)[1].split("\n|", 1)[1].split("\n\n")[0].split("\n")[2:]
    return [[c.strip(" *") for c in line.strip("|").split("|")] for line in lines]


class TestSavedResults(unittest.TestCase):
    def setUp(self):
        self.rules = pd.read_csv(DATA / "cash_rules.csv").set_index("Rule")
        self.splits = pd.read_csv(DATA / "cash_splits.csv").set_index("Seed")
        self.funding = pd.read_csv(DATA / "cash_funding_cost.csv").set_index("Cost_per_Dollar_Lent")
        self.gaps = pd.read_csv(DATA / "cash_gaps.csv").set_index(["Rule", "Compared_with"])

    def test_counts_and_rates_agree(self):
        everyone = self.rules.loc[ALL]
        total = everyone["Approved_Repaid"] + everyone["Approved_Defaulted"]
        self.assertEqual(total, 15988)
        for name, r in self.rules.iterrows():
            approved = r["Approved_Repaid"] + r["Approved_Defaulted"]
            self.assertAlmostEqual(approved / total, r["Approval_Rate"], places=4, msg=name)
            self.assertAlmostEqual(r["Approved_Defaulted"] / approved, r["Default_Rate_Approved"], places=4, msg=name)

    def test_gaps_are_the_difference_of_the_two_rules(self):
        cash = self.rules["Cash_per_Application"]
        for (a, b), gap in self.gaps.iterrows():
            self.assertAlmostEqual(cash[a] - cash[b], gap["Gap_per_Application"], places=1)
            self.assertTrue(gap["Low_95"] < gap["Gap_per_Application"] < gap["High_95"])

    def test_main_split_is_not_a_lucky_one(self):
        for rule in self.splits:
            low, high = self.splits[rule].min(), self.splits[rule].max()
            self.assertTrue(low <= self.rules.loc[rule, "Cash_per_Application"] <= high, rule)

    def test_no_funding_cost_gives_the_main_result(self):
        for rule in self.funding:
            self.assertAlmostEqual(self.funding.loc[0, rule], self.rules.loc[rule, "Cash_per_Application"], places=1)

    def test_claims_in_the_readme(self):
        mean = self.splits.mean()
        self.assertIn(f"earns {mean[LR] / mean[ALL] - 1:.0%} more than approving everyone", README)
        self.assertEqual((self.splits[LR] > self.splits[ALL]).sum(), 20)
        lift = self.splits[LR] / self.splits[ALL] - 1
        self.assertIn(f"all 20 splits ({lift.min():.0%} to {lift.max():.0%})", README)
        self.assertIn(f"XGBoost was ahead in {(self.splits[XGB] > self.splits[LR]).sum()} of 20 splits", README)
        self.assertIn(f"when XGBoost earned {mean[XGB] / mean[LR] - 1:.0%} more", README)
        self.assertLess(abs(mean[FICO] - mean[ALL]), 5)
        self.assertEqual(self.funding.loc[0.04, ALL], 0)
        self.assertIn(f"the model earns {money(self.funding.loc[0.04, LR])} per application", README)
        self.assertIn(f"the model keeps only {money(self.funding.loc[0.06, LR])}", README)
        g = self.gaps.loc[(LR, ALL)]
        self.assertIn(f"the gap is {money(g.iloc[0])} per application (95% interval {money(g.iloc[1])} to {money(g.iloc[2])})", README)

    def test_readme_results_table(self):
        names = {"Logistic Regression (chosen)": LR,
                 "Logistic Regression without the lender's interest rate": "Logistic Regression, no lender price"}
        rows = table_rows("Cash per application on test loans")
        self.assertEqual(len(rows), len(self.rules))
        for label, average, first, approved, auc in rows:
            key = names.get(label, label)
            r = self.rules.loc[key]
            self.assertEqual([average, first, approved, auc],
                             [money(self.splits[key].mean()), money(r["Cash_per_Application"]),
                              f"{r['Approval_Rate']:.0%}", f"{r['Test_AUC']:.3f}"], label)

    def test_readme_grade_table(self):
        grades = pd.read_csv(DATA / "grade_summary.csv").set_index("grade")
        rows = table_rows("Average cash per loan for each grade")
        self.assertEqual([r[0] for r in rows], list("ABCDEFG"))
        for grade, loans, rate, cash, decision in rows:
            g = grades.loc[grade]
            self.assertEqual([loans, rate, cash], [f"{g['Loans']:,.0f}", f"{g['Default_Rate']:.1%}", money(g["Net_per_Loan"])])
            self.assertEqual(decision, "lend" if g["Net_per_Loan"] > 0 else "do not lend")

    def test_dashboard_was_rebuilt_from_these_results(self):
        mean = self.splits.mean()
        self.assertIn(f"earns {mean[LR] / mean[ALL] - 1:.0%} more cash than approving everyone</h1>", PAGE)
        self.assertIn(f"<b>{money(mean[LR])}</b>", PAGE)
        for rule in self.splits:
            self.assertIn(f"{money(mean[rule])} on average", PAGE)

    def test_monitoring_numbers_in_the_readme(self):
        t = pd.read_csv(DATA / "monitoring_like_for_like.csv").set_index(["model", "period"]).loc[(LR, "2015")]
        self.assertIn(f"{t['actual_pct']:.1f}% of 2015 loans defaulted against {t['predicted_pct']:.1f}% predicted", README)


@unittest.skipUnless(RAW.exists(), "raw data is not in the repo")
class TestAgainstRawData(unittest.TestCase):
    """Counts the basics again with plain Python, without using any project code."""

    @classmethod
    def setUpClass(cls):
        cls.cash, cls.mature_2015 = defaultdict(list), []
        with open(RAW, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                bad = r["loan_status"].strip() == "Charged Off"
                cls.cash[r["grade"]].append((float(r["total_pymnt"]) - float(r["loan_amnt"]), bad))
                if r["term"].strip() == "36 months" and 42005 <= float(r["issue_d"]) < 42370:      # issued in 2015
                    cls.mature_2015.append(bad)

    def test_cash_and_default_rate_by_grade(self):
        for grade, g in pd.read_csv(DATA / "grade_summary.csv").set_index("grade").iterrows():
            loans = self.cash[grade]
            self.assertEqual(len(loans), g["Loans"])
            self.assertAlmostEqual(sum(c for c, _ in loans) / len(loans), g["Net_per_Loan"], places=1)
            self.assertAlmostEqual(sum(b for _, b in loans) / len(loans), g["Default_Rate"], places=3)

    def test_average_repaid_and_defaulted_loan(self):
        loans = [x for g in self.cash.values() for x in g]
        for bad, pattern in [(False, r"repaid loan gained \$([\d,]+)"), (True, r"defaulted loan lost \$([\d,]+)")]:
            values = [c for c, b in loans if b == bad]
            shown = float(re.search(pattern, README)[1].replace(",", ""))
            self.assertAlmostEqual(abs(sum(values) / len(values)), shown, delta=0.5)

    def test_default_rate_of_2015_loans(self):
        self.assertEqual(f"{sum(self.mature_2015) / len(self.mature_2015):.1%}", "14.7%")


if __name__ == "__main__":
    unittest.main()
