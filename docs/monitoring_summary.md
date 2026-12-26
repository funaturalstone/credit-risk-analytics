# Model monitoring summary

_Written by `src/run_monitoring.py`. Every number comes from `docs/data/monitoring_*.csv`._

**Recommendation: Recalibrate, no rebuild yet.** Reason: the models still rank loans well enough, but they predict too few defaults.

![Monitoring dashboard](monitoring_dashboard.png)

## What was found

1. **Ranking power held up.** On mature 36-month loans Gini moved from 0.32 to 0.35 in 2015 (Logistic Regression); 0.29 to 0.32 in 2015 (XGBoost). Across all finished loans the weakest year is 2017 (Logistic Regression, -6.2% against the benchmark), but those figures mix terms and loans that ended early, so they are not comparable and get no verdict. No verdict for 2016Q1, 2016Q2, 2016Q3, 2016Q4, 2017Q1, 2017Q2, 2017Q3, 2017Q4, 2018Q1, 2018Q2, 2018Q3, 2018Q4: fewer than 100 defaults among mature 36-month loans.
2. **The score distribution is stable.** Highest yearly score PSI: 0.062 (watch 0.10, act 0.25).
3. **Risk is underestimated after 2014.** Mature 36-month loans, the only fair comparison:

| Issued | Loans | Model | Actual bad rate | Predicted | Actual / predicted | Status |
|---|---|---|---|---|---|---|
| Benchmark | 4,019 | Logistic Regression | 12.66% | 13.03% | 0.97 | GREEN |
| Benchmark | 4,019 | XGBoost | 12.66% | 12.78% | 0.99 | GREEN |
| 2015 (to 2015-10) | 13,565 | Logistic Regression | 14.67% | 11.84% | 1.24 | AMBER |
| 2015 (to 2015-10) | 13,565 | XGBoost | 14.67% | 11.78% | 1.25 | AMBER |

4. **Inputs past the red PSI limit:**
   - `mort_acc`: up to 0.79, but at most 0.05 among loans with a value. The change is in how often the field is filled in, and the exact size depends on the floor used for empty bins.
   - `revol_util`: up to 0.48 (2018).
   - On watch: `fico_range_high` (2018), `fico_range_low` (2018), `int_rate` (2015, 2018), `purpose` (2018).

## Recalibrate or rebuild?

- **Recalibrating Logistic Regression:** one shift learned on loans issued 2015-01 to 2015-06 moves the prediction for 2015-07 to 2015-10 from 11.5% to 14.2% (actual 14.4%). The ranking does not change.
  - The average hides the risk groups. Lowest-risk fifth: 4.9% before, 6.2% after the shift, 5.8% with a slope as well, 5.1% actual. Highest-risk fifth: 20.6%, 25.0%, 25.6%, 27.2% actual.
- **Recalibrating XGBoost:** one shift learned on loans issued 2015-01 to 2015-06 moves the prediction for 2015-07 to 2015-10 from 11.5% to 14.2% (actual 14.4%). The ranking does not change.
  - The average hides the risk groups. Lowest-risk fifth: 3.3% before, 4.2% after the shift, 6.0% with a slope as well, 5.0% actual. Highest-risk fifth: 23.9%, 29.0%, 25.4%, 25.4% actual.
- **Does it depend on the choices made?** Logistic Regression, as reported: 11.5% to 14.2%, actual 14.4%; also trained on loans that had not run their term: 11.8% to 14.3%, actual 14.4%; maturity buffer of 2 months: 11.4% to 14.1%, actual 14.6%.
- **Retraining Logistic Regression** with the 2015-01 to 2015-06 loans added, tested on the same 6,325 loans: Gini 0.361 to 0.372, a change of +0.011 (95% interval +0.004 to +0.018, clear). Best case, with outcomes that came later. With only the outcomes known then: -0.025 (-0.040 to -0.011).
- **Retraining XGBoost** with the 2015-01 to 2015-06 loans added, tested on the same 6,325 loans: Gini 0.328 to 0.360, a change of +0.033 (95% interval +0.016 to +0.051, clear). Best case, with outcomes that came later. With only the outcomes known then: -0.008 (-0.032 to +0.019).
- **The lender's price carries most of the signal.** On mature 36-month loans from 2015 the interest rate alone gives a Gini of 0.35, Logistic Regression 0.35, and 0.26 without `int_rate` and `installment`. Without them the actual / predicted ratio is 1.10 instead of 1.24, but the riskiest fifth is then predicted at 19.3% instead of 21.2%, against 27.2% actual. So the price can explain part of the average gap, not the gap among the riskiest loans.

**Rebuild when** Gini falls more than 20% below the benchmark on a period with at least 100 defaults, or score PSI passes 0.25.

## Data quality

19 of 28 checks pass on 80,000 loans. Largest findings:

- `emp_length`, rule "No missing values": 4,669 rows fail (5.84%). Treatment: impute.
- `mort_acc`, rule "No missing values": 2,797 rows fail (3.50%). Treatment: impute.
- `revol_util`, rule "Utilisation at most 100%": 274 rows fail (0.34%). Treatment: keep, possible over-limit.
- `installment`, rule "Within 2% of the payment formula": 146 rows fail (0.18%). Treatment: keep, review.
- `funded_amnt`, rule "Funded in full": 123 rows fail (0.15%). Treatment: keep, review.

## Limits of this analysis

- The file ends in March 2019 and holds finished loans only. 60-month loans from November 2013 on and 36-month loans from November 2015 on had not all run their full term. Those that appear are the ones that ended early, so their bad rates are not comparable. Calibration of 60-month loans is untested.
- The recalibration test uses outcomes that came later than a real review would have had, so it shows the best case. On the full loan book, setting the default rates again every year did not close the gap in 2016 to 2018: see [basel_rules.md](basel_rules.md).
- PSI limits are a common rule of thumb. The Gini, calibration and minimum-default limits are choices made for this project.
- Rejected applicants are not in the data, so results describe approved loans only.
