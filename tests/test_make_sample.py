"""The sample is rebuilt in the original order, with Excel day numbers and whole numbers without decimals."""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import make_sample as ms  # noqa: E402


def full_file():
    rows = {"id": ["1", "2", "3"], "fico_range_low": ["660.0", "700.0", None], "int_rate": ["7.69", "10.0", "12.5"],
            "title": ["Version 2.0", None, "car"], **{c: [None] * 3 for c in ms.DATES}}
    return pd.DataFrame(rows, dtype=object).assign(issue_d=["Aug-2014", "Dec-2015", "Jan-2018"])


class TestMakeSample(unittest.TestCase):
    def test_order_dates_and_numbers(self):
        table = full_file()
        sample = ms.pick_loans([table.iloc[:2], table.iloc[2:]], pd.Series(["3", "1"]))
        self.assertEqual(sample["id"].tolist(), ["3", "1"])
        self.assertEqual(sample["issue_d"].tolist(), [43101, 41852])
        self.assertEqual(sample.loc[1, "fico_range_low"], "660")
        self.assertEqual(sample["int_rate"].tolist(), ["12.5", "7.69"])
        self.assertEqual(sample.loc[1, "title"], "Version 2.0")
        self.assertTrue(pd.isna(sample.loc[0, "fico_range_low"]))

    def test_missing_loan_stops(self):
        with self.assertRaises(SystemExit):
            ms.pick_loans([full_file()], pd.Series(["1", "9"]))

    def test_id_list(self):
        ids = pd.read_csv(ms.IDS, dtype=str)["id"]
        self.assertEqual((len(ids), ids.nunique()), (80_000, 80_000))


if __name__ == "__main__":
    unittest.main()
