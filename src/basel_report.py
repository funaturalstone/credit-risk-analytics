"""
The Basel page: turns the numbers from src/basel_rules.py into rules, tables and docs/basel_rules.md
"""

from pathlib import Path

import pandas as pd

import basel_rules as b
import full_data as full
import monitoring as m
from basel_rules import BANK, BORROWER, MET, NOT_MET, PARTLY, PRICE

BIS = "https://www.bis.org/basel_framework/chapter/CRE"
SOURCES = [
    ("Basel CRE36, minimum requirements for the IRB approach, version of 1 January 2023", f"{BIS}/36.htm?inforce=20230101&published=20221208"),
    ("Basel CRE32, risk components, version of 1 January 2023", "https://www.bis.org/committees/bcbs/basel-framework/81396/chapter.pdf"),
    ("Basel CRE31, risk weight functions (formula for other retail loans), version of 1 January 2023", "https://www.bis.org/committees/bcbs/basel-framework/81395/chapter.pdf"),
    ("Data: All Lending Club loan data, Kaggle, CC0", "https://www.kaggle.com/datasets/wordsforthewise/lending-club"),
]
RATINGS = (PRICE, BORROWER)
VANTAGE = "2013-11"             # from this month the score of rejected applications is reported to be of another type


def pct(x, digits=1) -> str:
    return f"{100 * x:.{digits}f}%"


def both(*statuses) -> str:
    return statuses[0] if len(set(statuses)) == 1 else PARTLY


def summary(f: dict) -> dict:
    """The figures that several rules share."""
    out = {}
    for name in RATINGS:
        t, totals = f[name]["tests"], f[name]["totals"]
        order = t.sort_values("band").groupby(["year", "age"])["actual"].apply(lambda s: s.is_monotonic_increasing)
        share = t["loans"] / t.groupby("year")["loans"].transform("sum")
        out[name] = {
            "tests": len(t), "different": int(t["different"].sum()), "in_range": int(t["in_range"].sum()),
            "ordered": bool(order.all()), "smallest": int(t["defaults"].min()), "above": int(t["above_conservative"].sum()),
            "outside_high": int((t["actual"] > t["range_high"]).sum()), "outside_low": int((t["actual"] < t["range_low"]).sum()),
            "share": share.max(), "ratio": (totals["actual"] / totals["pd"]).to_numpy(), "updated": (totals["actual"] / totals["updated_pd"]).to_numpy(),
            "covered": int((totals["actual"] <= totals["conservative_pd"]).sum())}
    return out


def basel_rows(f: dict) -> list:
    s, price, borrower = summary(f), f[PRICE], f[BORROWER]
    lgd, years, stress = f["lgd"], f["book"], price["stress"]
    average_lgd = (lgd["defaults"] * lgd["lgd"]).sum() / lgd["defaults"].sum()
    worst = lgd.loc[lgd["lgd"].idxmax()]
    lowest = min(f[k]["pools"]["pd"].min() for k in RATINGS)
    crisis, small = f["crisis"], pd.concat([f[k]["dev_years"] for k in RATINGS])["sum"]
    n_test, checks = len(b.TEST_YEARS), f["quality"]
    failed = checks[checks["failed"] > 0]
    waiting = int(failed["treatment"].str.startswith("Keep").sum())
    no_outside = {k: f[k]["sensitivity"].query("case == 'Without loans outside the credit policy'")["actual_to_pd"] for k in RATINGS}
    worst_year = int((price["past"]["actual"] / price["past"]["expected"]).idxmax())
    psi = max(max(f[k]["score_psi"].values()) for k in RATINGS)
    gini = {k: f"{min(f[k]['gini_new'].values()):.2f} to {max(f[k]['gini_new'].values()):.2f}" for k in RATINGS}
    alone = f"{min(f['rate_alone'].values()):.2f} to {max(f['rate_alone'].values()):.2f}"
    in_book = [" / ".join(f"{v:.2f}" for v in g.values()) for g in (price["gini_book"], f["rate_alone_book"])]
    unseen = {k: f[k]["sensitivity"].query("case.str.startswith('Tested only')", engine="python")["actual_to_pd"] for k in RATINGS}
    beats = min(price["gini_new"][y] - f["rate_alone"][y] for y in f["rate_alone"])

    def ratios(k, key="ratio"):
        return " / ".join(f"{100 * (x - 1):+.0f}%" for x in s[k][key])

    signs = [b.sign_status(f[k]["wrong_signs"]) for k in RATINGS]
    wrong = "; ".join(f"{k.lower()}: {', '.join(f'{c} ({v:+.2f})' for c, v in f[k]['wrong_signs'].items()) or 'none'}" for k in RATINGS)
    biased = [NOT_MET if (abs(s[k]["ratio"] - 1) > b.BIAS_LIMIT).any() else MET for k in RATINGS]
    # topic, rule, Basel paragraph, evidence, status
    return [
        ("Default", "Default = more than 90 days late, or signs the borrower will not pay, such as a write-off", "CRE36.68, 36.69",
         f"Counted from the last payment, late loans included. Loans that passed 90 days late and recovered cannot be seen. {f['hardship_repaid']:,} repaid loans had a hardship plan, which may also count. A write-off can come before the 90 days, so some defaults are dated a little late (at least {f['written_off_late']:,}).",
         PARTLY),
        ("PD", "PD is the average of past one-year default rates", "CRE36.63, 36.82",
         f"The whole book every January, {years.index.min()} to {years.index.max()}: new and running loans. The PDs come from {f['dev_loan_years']:,} loan-years up to {max(b.DEV_YEARS)}. A loan counts once for every January it is on the book.", MET),
        ("PD", "PD of at least 0.05%", "CRE32.58", f"Lowest pool: {pct(lowest, 2)}.", MET if lowest >= b.PD_FLOOR else NOT_MET),
        ("PD", "At least five years of history", "CRE36.82", f"{b.longest_run(b.DEV_YEARS)} years in a row, {min(b.DEV_YEARS)} to {max(b.DEV_YEARS)}; the third loan year has {int(price['pools']['years'].min())}.",
         MET if price["pools"]["years"].min() >= b.MIN_YEARS else NOT_MET),
        ("PD", "A fair mix of good and bad years", "CRE36.82",
         f"The US recession is there but thin: {crisis['loan_years']:,} loan-years ({crisis['loans']:,} different loans) and {crisis['defaults']} defaults in 2008 to 2010, against {int(years.loc[2015, 'size']):,} loans in 2015. "
         f"{pct(crisis['outside'], 0)} of those defaults are loans outside the lender's own credit policy, which are almost absent from the later years. The file covers one downturn.",
         PARTLY),
        ("PD", "Add a margin for likely errors, larger when data are weak", "CRE36.67",
         f"Margin = {b.CONFIDENCE:.0%} upper bound of the average. Enough for the whole book in {s[PRICE]['covered']} of {n_test} test years with the lender's price and {s[BORROWER]['covered']} of {n_test} with borrower facts only. By pool it is too small in {s[PRICE]['above']} and {s[BORROWER]['above']} of {s[PRICE]['tests']} pool-years.",
         both(*(b.share_status(s[k]["covered"], n_test) for k in RATINGS))),
        ("Pools", "Pools separate different levels of risk", "CRE36.16",
         f"In every test year and loan age, actual defaults rise from band to band: {'yes' if s[PRICE]['ordered'] else 'no'} with the lender's price, {'yes' if s[BORROWER]['ordered'] else 'no'} with borrower facts only.",
         both(*(MET if s[k]["ordered"] else NOT_MET for k in RATINGS))),
        ("Pools", "Enough loans in each pool, and no pool too large", "CRE36.24",
         f"Enough in the test years: at least {min(s[k]['smallest'] for k in RATINGS)} defaults per pool and year. Not in the years the PDs come from: {int((small < m.MIN_DEFAULTS).sum())} of {len(small)} pool-years have fewer than {m.MIN_DEFAULTS} (own minimum), "
         f"and each year counts equally in the PD. Largest pool: {pct(max(s[k]['share'] for k in RATINGS), 0)} of the loans (own maximum {b.MAX_SHARE:.0%}).",
         MET if small.min() >= m.MIN_DEFAULTS and min(s[k]["smallest"] for k in RATINGS) >= m.MIN_DEFAULTS and max(s[k]["share"] for k in RATINGS) <= b.MAX_SHARE else PARTLY),
        ("Pools", "Take the age of the loan into account", "CRE36.17 and footnote 2",
         f"Pools are split by first, second and later years. In {max(b.TEST_YEARS)} the rates were " + ", ".join(pct(x) for x in f["age"].query(f"year == {max(b.TEST_YEARS)}")["mean"]) + ".",
         MET),
        ("Pools", "Keep late loans apart from the others", "CRE36.17 (3)",
         f"Known only at the end of the file ({full.month_name(f['end'])}), not for earlier years. The pools mix them.", NOT_MET),
        ("Loss", "A PD, a loss rate (LGD) and an amount owed (EAD) per pool", "CRE36.17",
         "PD per pool. One LGD for all pools. EAD is the unpaid principal, without unpaid interest.", PARTLY),
        ("Loss", "LGD is an economic loss: discounted, with collection costs", "CRE36.76",
         f"{pct(average_lgd, 0)} of unpaid principal is lost after recovery fees ({lgd['defaults'].sum():,} defaults). Recoveries have no dates, so they cannot be discounted, and some may still arrive after the file ends. The first makes the true loss higher, the second lower.", PARTLY),
        ("Loss", "LGD fits a downturn, and is at least 30%", "CRE36.83, CRE32.58",
         f"The worst year is used: {pct(worst['lgd'], 0)} for defaults in {int(worst['default_year'])}, above the average and the floor. It rests on {int(worst['defaults'])} loans and is not discounted (rule 12).",
         PARTLY if worst["lgd"] >= max(average_lgd, b.LGD_FLOOR) else NOT_MET),
        ("Model", "Good predictive power", "CRE36.33 (1)",
         f"Gini on new loans in their first twelve months, issued 2015 to 2017: {gini[PRICE]} with the lender's price, {gini[BORROWER]} with borrower facts only. The lender's interest rate alone: {alone}. On the whole books of 2016 / 2017 / 2018: {in_book[0]} with the lender's price, {in_book[1]} for the rate alone. "
         + ("The model adds almost nothing to the rate." if beats < 0.01 else "The model adds to the rate."),
         PARTLY if beats < 0.01 else MET),
        ("Model", "Right on average, with no known material bias", "CRE36.33 (1)",
         f"Actual defaults against PD in 2016 / 2017 / 2018: {ratios(PRICE)} with the lender's price, {ratios(BORROWER)} with borrower facts only. Own limit: {b.BIAS_LIMIT:.0%}. Without early loans outside the credit policy the gap is larger: "
         + " and ".join(" / ".join(f"{100 * (x - 1):+.0f}%" for x in no_outside[k]) for k in RATINGS) + ". Too low on average, but too high for the safest grades (see weak spots).", both(*biased)),
        ("Model", "The inputs make sense", "CRE36.25, 36.33 (1)", f"Inputs that push the wrong way: {wrong}. Below {b.SMALL_COEFFICIENT} counts as no effect.", both(*signs)),
        ("Data", "Check inputs for accuracy, completeness and fit", "CRE36.33 (2)",
         f"{len(checks)} automatic checks on {f['rows']:,} loans: {len(failed)} find problems. {len(failed) - waiting} are missing values that the model fills in; {waiting} are odd values that are only marked, with nobody to review them.",
         MET if failed.empty else PARTLY),
        ("Data", "The data represent the lender's real borrowers", "CRE36.33 (3), 36.66",
         f"Every loan issued to {b.LAST_DEV_ISSUE} is used ({f['dev_loans']:,}), finished or not. Scores of later loans are stable (highest PSI {psi:.2f}). But the early years hold loans outside the credit policy, and there were no loans to two borrowers before 2015.", PARTLY),
        ("Testing", "Test on loans the model did not see, and on a later period", "CRE36.36 (2)",
         f"Built on loans and defaults up to December {max(b.DEV_YEARS)}, tested on {min(b.TEST_YEARS)} to {max(b.TEST_YEARS)}, {int(price['totals']['loans'].sum()):,} loan-years. "
         f"{' / '.join(pct(x, 0) for x in f['seen'].values())} of them are loans already used to build the model, in later years of their life. On the other loans alone, actual defaults against PD: "
         + " and ".join(" / ".join(f"{100 * (x - 1):+.0f}%" for x in unseen[k]) for k in RATINGS) + ".", MET),
        ("Testing", "Say where the model does not work", "CRE36.36 (3)", "See the table of weak spots below.", MET),
        ("Testing", "Actual defaults fall in the expected range of each grade", "CRE36.123",
         f"Range = past swings between years. Inside it: {s[PRICE]['in_range']} of {s[PRICE]['tests']} pool-years with the lender's price, {s[BORROWER]['in_range']} of {s[BORROWER]['tests']} with borrower facts only. The range is wide, so this is an easy test. An exact test at the {b.SIGNIFICANCE:.0%} level is harder: the rate differs from the PD in {s[PRICE]['different']} and {s[BORROWER]['different']} of them, though with this many loans even small gaps count. "
         f"Outside the range, {s[PRICE]['outside_high'] + s[BORROWER]['outside_high']} are above it and {s[PRICE]['outside_low'] + s[BORROWER]['outside_low']} below.",
         both(*(b.share_status(s[k]["in_range"], s[k]["tests"]) for k in RATINGS))),
        ("Testing", "Written limits, and raise the estimates when defaults stay higher", "CRE36.126",
         f"Limits are in the code. Setting the PDs again every January does not close the gap: {ratios(PRICE, 'updated')} and {ratios(BORROWER, 'updated')}.",
         PARTLY),
        ("Testing", "Validate regularly, at least once a year", "CRE36.33 (6), 36.123", "One command repeats everything. Nobody runs it on a schedule.", PARTLY),
        ("Capital", "Stress test the capital with at least a mild recession", "CRE36.50, 36.51",
         f"On the {stress['book_usd'] / 1e9:.1f} billion USD still owed: every PD times {stress['multiplier']:.2f}, as in the worst year seen ({worst_year}, when {pct(f['outside'][worst_year], 0)} of defaults were loans outside the credit policy). Capital goes from {pct(stress['capital_now'])} to {pct(stress['capital_stressed'])} "
         f"and one-year expected loss from {pct(stress['loss_now'])} to {pct(stress['loss_stressed'])}. One simple scenario, no link to the economy.", PARTLY),
        ("Governance", "People review the model's ratings, and overrides are recorded", "CRE36.33 (4) and (5), 36.44", "No approval process exists.", BANK),
        ("Governance", "The board approves the rating system", "CRE36.54", "No board.", BANK),
        ("Governance", "An independent unit runs it and an independent audit reviews it every year", "CRE36.57, 36.59", "One person built and tested this.", BANK),
        ("Governance", "Used in real decisions for at least three years", "CRE36.60, 36.61", "Never used for a real decision.", BANK),
    ]


def rejected_line(f: dict) -> str:
    r = f["rejected"]
    early = r[(r["month"] < VANTAGE) & r["Risk_Score"].between(300, 850)]          # 0 is not a score
    lowest = f["accepted_scores"].loc[f["accepted_scores"]["issue_year"].between(2009, 2013), "fico_range_low"].min()
    below = early.loc[early["Risk_Score"] < lowest, "applications"].sum() / early["applications"].sum()
    total = r["applications"].sum()
    return (f"**Rejected applicants.** {total / 1e6:.1f} million applications were rejected, against {f['rows'] / 1e6:.2f} million loans. Up to October 2013, "
            f"{pct(below, 0)} of the rejected ones with a valid score (300 to 850) were below {lowest:.0f}, the lowest score among loans of 2009 to 2013. Nobody knows how they would have repaid, "
            "so the model must not be used on people the lender turns away today. Later scores are reported to be of another type and are not compared.")


def table(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def verdict(f: dict) -> str:
    low = [k for k in RATINGS if (f[k]["totals"]["actual"] > f[k]["totals"]["pd"]).all()]
    if len(low) < len(RATINGS):
        return "**Not ready for real use.** See the rules that are not met."
    s = summary(f)
    order = "Within each loan age, the pools put loans in the right order of risk" if all(s[k]["ordered"] for k in RATINGS) else "Within a loan age, the pools do not always put loans in the right order of risk"
    gain = min(f[PRICE]["gini_new"][y] - f["rate_alone"][y] for y in f["rate_alone"])
    rank = "the model with the lender's price hardly ranks better than that price alone" if gain < 0.01 else "the model with the lender's price ranks better than that price alone"
    return f"**Not ready for real use.** More loans defaulted than the PDs said in all three test years, with both models. {order}; {rank}."


def page(f: dict, basel: pd.DataFrame) -> str:
    count = basel["status"].value_counts()
    cases = pd.concat([f[k]["sensitivity"] for k in RATINGS])
    low, high = cases[["actual_to_pd", "actual_to_loan_weighted_pd"]].min().min(), cases[["actual_to_pd", "actual_to_loan_weighted_pd"]].max().max()
    plain = cases["actual_to_pd"]
    under = (f"In every case the actual rate was above the PD, by {100 * (plain.min() - 1):.0f}% to {100 * (plain.max() - 1):.0f}%, and by up to {100 * (high - 1):.0f}% with weighted PDs." if low > 1
             else f"Actual / PD went from {low:.2f} to {high:.2f}.")
    lines = [
        "# Basel rules: where this project stands", "", "_Written by `src/basel_rules.py`. Every number comes from the data._", "",
        f"**{count.get(MET, 0)} of {len(basel)} Basel rules met**, {count.get(PARTLY, 0)} partly, {count.get(NOT_MET, 0)} not met, {count.get(BANK, 0)} need a real bank.", "",
        verdict(f), "",
        "This is a learning exercise on US loans. MET is this project's own reading, not an approval. Basel's rules are for banks that ask to use their own estimates for capital; "
        "a national supervisor turns them into law. Where Basel leaves a limit to the bank, the limit here is this project's choice.", "",
        "## 1. Basel rules", ""]
    lines += table(["#", "Topic", "Rule", "Basel", "Evidence", "Status"],
                   [(r.no, r.topic, r.rule, r.place, r.evidence, f"**{r.status}**") for r in basel.itertuples()])
    lines += ["## 2. PD against what happened", "",
              "Each January, every loan on the book that is not in default. A default is dated four months after the last payment, when the loan passes 90 days late. The file shows only the last payment before March 2019, so a payment made after a default moves its date. "
              f"Loans that start and default inside one calendar year are never on the book in January: {' / '.join(f'{v:,}' for v in f['missed'].values())} defaults in {' / '.join(map(str, b.TEST_YEARS))} are not counted here. "
              f"The PDs come from {min(b.DEV_YEARS)} to {max(b.DEV_YEARS)}. \"Set again\" uses every year known by that January.", ""]
    lines += table(["Model", "Year", "Loans", "Defaults", "Actual", "PD", "Conservative PD", "PD set again"],
                   [(k, r.year, f"{r.loans:,}", f"{r.defaults:,}", pct(r.actual, 2), pct(r.pd, 2), pct(r.conservative_pd, 2), pct(r.updated_pd, 2)) for k in RATINGS for r in f[k]["totals"].itertuples()])
    lines += [f"**Does this depend on the choices made here?** Repeated with the default dated a month earlier or later or by the number of instalments paid, 4 or 10 score bands, 36-month loans only, only loans that were not used to build the model, "
              f"without early loans outside the credit policy, and with PDs weighted by the number of loans. {under} The size changes, the direction does not. "
              "The data do not say why defaults rose.", "",
              "## 3. PD per pool", "", f"Band 1 has the lowest risk. The actual rate is for {min(b.TEST_YEARS)} to {max(b.TEST_YEARS)} together.", ""]
    rows = []
    for k in RATINGS:
        seen = f[k]["tests"].groupby(["band", "age"])[["loans", "defaults"]].sum()
        for r in f[k]["pools"].itertuples():
            t = seen.loc[(r.band, r.age)]
            rows.append((k, r.band + 1, b.AGES[r.age], pct(r.pd, 2), pct(r.conservative_pd, 2), f"{pct(r.range_low)} to {pct(r.range_high)}", pct(t["defaults"] / t["loans"], 2), f"{int(t['defaults']):,}"))
    lines += table(["Model", "Band", "Age of the loan", "PD", "Conservative PD", "Expected range", "Actual", "Defaults"], rows)
    lines += ["## 4. Weak spots", "", f"Actual defaults against PD, {min(b.TEST_YEARS)} to {max(b.TEST_YEARS)}. Above 1 = the PD is too low, below 1 = too high.", ""]
    other = f[BORROWER]["weak"].set_index(["split", "group"])
    lines += table(["Split", "Group", "Loan-years", "Actual", "PD, with the lender's price", "Actual / PD", "PD, borrower facts only", "Actual / PD"],
                   [(r.split, r.group, f"{r.loans:,}", pct(r.actual), pct(r.predicted), f"{r.actual / r.predicted:.2f}", pct(p), f"{r.actual / p:.2f}")
                    for r in f[PRICE]["weak"].itertuples() for p in [other.loc[(r.split, r.group), "predicted"]]])
    lines += [rejected_line(f), "", "## 5. Documents", ""] + [f"- [{text}]({url})" for text, url in SOURCES]
    return "\n".join(lines) + "\n"


def write(f: dict, out: Path):
    basel = pd.DataFrame(basel_rows(f), columns=["topic", "rule", "place", "evidence", "status"])
    basel.insert(0, "no", range(1, len(basel) + 1))
    (out / "data").mkdir(parents=True, exist_ok=True)
    def stacked(key):
        return pd.concat([f[k][key].assign(model=k) for k in RATINGS]).set_index("model").reset_index()
    tables = {"rules": basel, "pools": stacked("pools"), "backtest": stacked("tests"), "years": stacked("totals"),
              "issue_years": stacked("issue_years"),
              "weak_spots": stacked("weak"), "sensitivity": stacked("sensitivity"), "loss": f["lgd"], "data_quality": f["quality"]}
    for name, t in tables.items():
        t.to_csv(out / "data" / f"basel_{name}.csv", index=False, float_format="%.6g")
    (out / "basel_rules.md").write_text(page(f, basel), encoding="utf-8")
    print(basel["status"].value_counts())
    print("Wrote", out / "basel_rules.md")
