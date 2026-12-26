"""Checks of the Basel rules: the calculations on small cases with known answers, and that the
page and README show the saved results."""
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import basel_report
import basel_rules as b
import full_data as full
import monitoring as m


def raw_loans(rows):
    """rows: (issue month, last payment month or None, status)"""
    df = pd.DataFrame(rows, columns=["issue_d", "last_pymnt_d", "loan_status"])
    return df.assign(term=" 36 months", emp_length="2 years", application_type="Individual", annual_inc=50_000.0, dti=10.0,
                     annual_inc_joint=np.nan, dti_joint=np.nan, purpose="car", home_ownership="RENT")


class TestLifeOfALoan(unittest.TestCase):
    def setUp(self):
        self.loans = full.add_life(raw_loans([
            ("Jan-2015", "Aug-2015", "Charged Off"),                     # September missed, over 90 days late in December
            ("Jan-2015", None, "Charged Off"),                           # never paid
            ("Jan-2015", "Jun-2016", "Fully Paid"),
            ("Jan-2015", "Mar-2019", "Current"),                         # sets the end of the file
            ("Jan-2015", "Nov-2018", "Late (31-120 days)"),              # over 90 days by March 2019
            ("Jan-2015", "Dec-2018", "Late (31-120 days)"),              # not yet
            ("Jan-2008", "Aug-2008", full.OLD_POLICY + "Charged Off")]))

    def test_months(self):
        self.assertEqual(full.month_name(full.month_number(pd.Series(["Dec-2015"]))[0]), "2015-12")
        self.assertEqual(full.month_number(pd.Series(["Jan-2016"]))[0], full.january(2016))

    def test_default_month(self):
        names = [None if np.isnan(x) else full.month_name(x) for x in self.loans["default_month"]]
        self.assertEqual(names, ["2015-12", "2015-05", None, None, "2019-03", None, "2008-12"])

    def test_end(self):
        self.assertEqual(self.loans["end_month"].iloc[2], full.january(2016) + 5)
        self.assertTrue(np.isinf(self.loans["end_month"].iloc[[3, 5]]).all())

    def test_joint_loans_use_joint_income(self):
        raw = raw_loans([("Jan-2017", "Mar-2019", "Current")]).assign(application_type="Joint App", annual_inc_joint=90_000.0, dti_joint=7.0)
        out = full.add_life(raw)
        self.assertEqual((out["annual_inc"][0], out["dti"][0]), (90_000, 7))


    def test_default_dated_by_instalments_ignores_the_gap_before_a_late_payment(self):
        j = full.january(2012)
        loans = pd.DataFrame({"issue": j, "installment": 100.0, "total_pymnt": [250.0, 300.0, 0.0, 900.0], "recoveries": [0.0, 50.0, 0.0, 0.0],
                              "default_month": [j + 16, j + 16, j + 4, np.nan]})
        out = full.default_by_instalments(loans)
        self.assertEqual(out[:3].tolist(), [j + 6, j + 6, j + 4])            # two full instalments paid, then the fourth one missed
        self.assertTrue(np.isnan(out[3]))


class TestSavedCopy(unittest.TestCase):
    def test_old_or_unfinished_copies_are_not_used(self):
        with tempfile.TemporaryDirectory() as folder:
            source, copy = Path(folder) / "file.csv", Path(folder) / "copy.pkl"
            source.write_text("x")
            os.utime(source, (1, 1))
            self.assertIsNone(full.saved_copy(copy, source, ["a"]))
            full.save_copy(pd.DataFrame({"a": [1]}), copy)
            self.assertEqual(full.saved_copy(copy, source, ["a"])["a"].tolist(), [1])
            self.assertIsNone(full.saved_copy(copy, source, ["a", "b"]))                      # the list of columns has changed
            with mock.patch.object(pd.DataFrame, "to_pickle", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                full.save_copy(pd.DataFrame({"a": [2]}), copy)
            self.assertEqual(full.saved_copy(copy, source, ["a"])["a"].tolist(), [1])         # the good copy is still there

    def test_download_command_creates_the_folder(self):
        commands = [line for line in full.__doc__.splitlines() if "curl" in line]
        self.assertEqual(len(commands), 2)
        self.assertTrue(all("--create-dirs" in c for c in commands))


class TestYearlyBook(unittest.TestCase):
    def test_who_is_on_the_book(self):
        j = full.january
        loans = pd.DataFrame({
            "issue": [j(2015), j(2014), j(2015) - 1, j(2010), j(2013)],
            "end_month": [np.inf, j(2015) + 11, j(2015) + 12, j(2014), j(2015)],
            "default_month": [np.nan, j(2015) + 11, j(2015) + 12, np.nan, np.nan]})
        book = b.yearly_book(loans, [2015])
        self.assertEqual(book["loan"].tolist(), [1, 2, 4])       # 0 starts that month, 3 ended before
        self.assertEqual(book["bad"].tolist(), [1, 0, 0])        # December counts, next January does not
        self.assertEqual(book["age"].tolist(), [1, 0, 2])


class TestPd(unittest.TestCase):
    def test_average_of_years(self):
        best, safe, low, high = b.yearly_average([0.02, 0.04, 0.06])
        # t(0.95, 2) = 2.9200, standard deviation 0.02
        self.assertAlmostEqual(best, 0.04)
        self.assertAlmostEqual(safe, 0.04 + 2.9200 * 0.02 / 3 ** 0.5, places=5)
        self.assertAlmostEqual(high, 0.04 + 2.9200 * 0.02 * (4 / 3) ** 0.5, places=5)
        self.assertEqual(low, 0.0)

    def test_floor(self):
        self.assertEqual(b.yearly_average([0.0, 0.0, 0.0])[0], b.PD_FLOOR)

    def test_small_bad_year_counts_as_much_as_a_large_good_one(self):
        book = pd.DataFrame({"band": 0, "age": 0, "year": [2009] * 10 + [2010] * 90, "bad": [1] * 5 + [0] * 5 + [0] * 90})
        row = b.pool_pd(book).iloc[0]
        self.assertAlmostEqual(row["pd"], 0.25)
        self.assertAlmostEqual(row["loan_weighted_pd"], 0.05)

    def test_updated_pd_uses_earlier_years_only(self):
        book = pd.DataFrame({"band": 0, "age": 0, "year": np.repeat([2014, 2015, 2016, 2017], 10),
                             "bad": np.concatenate([[1] * k + [0] * (10 - k) for k in (1, 3, 5, 9)])})
        out = b.yearly_totals(book, b.pool_pd(book[book["year"] < 2016]), [2016, 2017])
        np.testing.assert_allclose(out["pd"], [0.2, 0.2])
        np.testing.assert_allclose(out["updated_pd"], [0.2, 0.3])

    def test_limiting_the_tested_loans_leaves_the_pd_alone(self):
        book = pd.DataFrame({"band": 0, "age": 0, "year": np.repeat([2014, 2015, 2016], 10), "bad": [1] * 2 + [0] * 8 + [1] * 4 + [0] * 6 + [1] * 5 + [0] * 5})
        tested = np.r_[np.zeros(20, bool), np.arange(10) < 5]
        out = b.yearly_totals(book, b.pool_pd(book[book["year"] < 2016]), [2016], tested).iloc[0]
        self.assertEqual((out["loans"], out["actual"]), (5, 1.0))
        self.assertAlmostEqual(out["pd"], 0.3)
        self.assertAlmostEqual(out["updated_pd"], 0.3)

    def test_backtest(self):
        pools = pd.DataFrame({"band": [0], "age": [0], "pd": [0.05], "conservative_pd": [0.06], "range_low": [0.02], "range_high": [0.08]})
        book = pd.DataFrame({"band": 0, "age": 0, "year": np.repeat([2016, 2017], 1000), "bad": np.r_[np.arange(1000) < 50, np.arange(1000) < 90].astype(int)})
        out = b.backtest(pools, book)
        self.assertEqual(out["different"].tolist(), [False, True])
        self.assertEqual(out["above_conservative"].tolist(), [False, True])
        self.assertEqual(out["in_range"].tolist(), [True, False])


class TestLossAndCapital(unittest.TestCase):
    def test_loss_given_default(self):
        loans = pd.DataFrame({"status": ["Charged Off", "Charged Off", "Fully Paid", "Charged Off"],
                              "default_month": [full.january(2015), full.january(2015) + 11, np.nan, full.january(2018)],
                              "funded_amnt": 1000.0, "total_rec_prncp": [500.0, 0.0, 1000.0, 0.0],
                              "recoveries": [100.0, 0.0, 0.0, 0.0], "collection_recovery_fee": [20.0, 0.0, 0.0, 0.0]})
        out = b.loss_given_default(loans, full.january(2019))
        self.assertEqual(out["default_year"].tolist(), [2015])                     # 2018 is too recent
        self.assertAlmostEqual(out["lgd"][0], ((1 - 80 / 500) + 1) / 2)

    def test_capital_matches_a_published_example(self):
        # Example risk weights for "other retail" at LGD 45%, from the copy of Basel's table in the
        # Saudi Central Bank rulebook: https://rulebook.sama.gov.sa/en/node/4220
        for pd_, weight in ((0.01, 45.77), (0.05, 66.42), (0.20, 100.28)):
            self.assertAlmostEqual(100 * 12.5 * float(b.capital_rate(pd_, 0.45)), weight, places=1)

    def test_stress_raises_loss_by_the_multiplier(self):
        out = b.stress(pd.DataFrame({"out_prncp": [100.0, 300.0], "conservative_pd": [0.02, 0.04]}), 0.9, 1.5)
        self.assertAlmostEqual(out["loss_now"], 0.9 * 0.035)
        self.assertAlmostEqual(out["loss_stressed"] / out["loss_now"], 1.5)
        self.assertGreater(out["capital_stressed"], out["capital_now"])


class TestInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng, n = np.random.default_rng(1), 3000
        df = pd.DataFrame({c: rng.normal(100, 10, n) for c in m.NUMERIC})
        df["purpose"], df["home_ownership"] = rng.choice(["car", "other"], n), rng.choice(["RENT", "OWN"], n)
        risk = (df["dti"] - 100) / 10 + (df["purpose"] == "car") + (df["annual_inc"] - 100) / 10   # income pushes the wrong way
        cls.df, y = df, (rng.random(n) < 1 / (1 + np.exp(1 - risk))).astype(int)
        cls.model = m.build_models()["Logistic Regression"].fit(df[m.FEATURES], y)

    def test_wrong_direction(self):
        wrong = b.wrong_signs(self.model)
        self.assertIn("annual_inc", wrong)
        self.assertNotIn("dti", wrong)
        self.assertEqual([b.sign_status(x) for x in (wrong, {"pub_rec": -0.02}, {})], [b.NOT_MET, b.PARTLY, b.MET])

    def test_small_helpers(self):
        self.assertEqual(b.longest_run([2007, 2008, 2010, 2011, 2012]), 3)
        self.assertEqual([b.share_status(n, 3) for n in (3, 1, 0)], [b.MET, b.PARTLY, b.NOT_MET])


class TestRejected(unittest.TestCase):
    def test_a_score_of_zero_is_not_a_low_score(self):
        f = {"rows": 10, "accepted_scores": pd.DataFrame({"issue_year": [2010], "fico_range_low": [660], "loans": [5]}),
             "rejected": pd.DataFrame({"month": "2012-01", "Risk_Score": [0, 600, 700, np.nan], "applications": [50, 30, 10, 10]})}
        self.assertIn("75% of the rejected ones", basel_report.rejected_line(f))


class TestPublished(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = ROOT / "docs" / "data"
        cls.rules = pd.read_csv(data / "basel_rules.csv")
        cls.years, cls.backtest = pd.read_csv(data / "basel_years.csv"), pd.read_csv(data / "basel_backtest.csv")
        cls.sensitivity = pd.read_csv(data / "basel_sensitivity.csv")
        cls.page = (ROOT / "docs" / "basel_rules.md").read_text(encoding="utf-8")
        cls.section = (ROOT / "README.md").read_text(encoding="utf-8").split("## Basel rules")[1].split("\n## ")[0]

    def test_every_rule_has_a_paragraph_and_a_known_status(self):
        self.assertTrue(set(self.rules["status"]) <= {b.MET, b.PARTLY, b.NOT_MET, b.BANK})
        self.assertFalse(self.rules.isna().any().any())
        self.assertTrue(self.rules["place"].str.startswith("CRE3").all())

    def test_readme_shows_the_saved_counts(self):
        self.assertIn(f"**{(self.rules['status'] == b.MET).sum()} of {len(self.rules)} Basel rules met**", self.page)
        counts = self.rules["status"].value_counts()
        for status in (b.MET, b.PARTLY, b.NOT_MET, b.BANK):
            self.assertRegex(self.section, rf"\| {re.escape(status)} \| {counts.get(status, 0)} \|")

    def test_readme_shows_the_saved_rates(self):
        for r in self.years.itertuples():
            self.assertIn(f"{100 * r.actual:.1f}%", self.section)
            self.assertIn(f"{100 * r.pd:.1f}%", self.section)
        ratio = self.sensitivity["actual_to_pd"]
        self.assertIn(f"{100 * (ratio.min() - 1):.0f}% to {100 * (ratio.max() - 1):.0f}% above the PD in every case", self.section)
        price = self.sensitivity[self.sensitivity["model"] == b.PRICE].groupby("case")["actual_to_pd"].agg(["min", "max"])
        outside, main = (100 * (price.loc[c] - 1) for c in ("Without loans outside the credit policy", "As reported"))
        self.assertIn(f"{outside['min']:.0f}% to {outside['max']:.0f}% with the lender's price, instead of {main['min']:.0f}% to {main['max']:.0f}%", self.section)

    def test_readme_does_not_promise_that_updating_works(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue((self.years["actual"] > self.years["updated_pd"]).all())
        self.assertNotIn("needs recalibrating, not rebuilding", readme)

    def test_power_bi_workbook_holds_the_saved_yearly_results(self):
        data = ROOT / "docs" / "data"
        issued = pd.read_csv(data / "basel_issue_years.csv").query("model == \"With the lender's price\"")
        self.assertEqual(list(issued["loans_issued"]), ["2014 and earlier", "2015", "2016", "2017"])
        self.assertTrue((issued["gini"].between(issued["gini_low"], issued["gini_high"])).all())
        book = pd.ExcelFile(ROOT / "docs" / "powerbi" / "monitoring_powerbi.xlsx")
        sheet = book.parse("full_issue_years")
        np.testing.assert_allclose(sheet["Gini"], issued["gini"], atol=0.00006)
        np.testing.assert_allclose(sheet["Score PSI"], issued["score_psi"], atol=0.00006)
        years = self.years[self.years["model"] == "With the lender's price"]
        sheet = book.parse("full_book_years")
        np.testing.assert_allclose(sheet["Actual (%)"], 100 * years["actual"], atol=0.006)
        np.testing.assert_allclose(sheet["Predicted (%)"], 100 * years["pd"], atol=0.006)

    def test_pools_add_up_to_the_years(self):
        by_year = self.backtest.groupby(["model", "year"])[["loans", "defaults"]].sum()
        saved = self.years.set_index(["model", "year"])[["loans", "defaults"]]
        self.assertTrue((by_year.sort_index() == saved.sort_index()).all().all())

    @unittest.skipUnless((full.FOLDER / "accepted_columns.pkl").exists(), "full data not in the repo")
    def test_yearly_defaults_match_a_second_calculation(self):
        """Counts the 2017 book again with calendar dates, without the project's month numbers."""
        raw = pd.read_pickle(full.FOLDER / "accepted_columns.pkl")[["issue_d", "last_pymnt_d", "loan_status"]].astype(str)
        issue = pd.to_datetime(raw["issue_d"], format="%b-%Y")
        paid = pd.to_datetime(raw["last_pymnt_d"], format="%b-%Y", errors="coerce").fillna(issue)
        late = paid + pd.DateOffset(months=4)
        lost = raw["loan_status"].str.contains("Charged Off|Default") | (raw["loan_status"].str.contains("Late") & (late <= "2019-03-01"))
        repaid = raw["loan_status"].str.contains("Fully Paid")
        ended = (repaid & (paid < "2017-01-01")) | (lost & (late < "2017-01-01"))
        book = (issue < "2017-01-01") & ~ended
        saved = self.years[self.years["year"] == 2017]
        self.assertEqual(saved["loans"].unique().tolist(), [int(book.sum())])
        self.assertEqual(saved["defaults"].unique().tolist(), [int((book & lost & (late < "2018-01-01")).sum())])


if __name__ == "__main__":
    unittest.main()
