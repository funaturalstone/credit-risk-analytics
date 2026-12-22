# Model monitoring summary

_Written by `src/run_monitoring.py`. Every number comes from `docs/data/monitoring_*.csv`._

**Recommendation: Recalibrate, no rebuild yet.** Reason: the models still rank loans well enough, but they predict too few defaults.

![Monitoring dashboard](monitoring_dashboard.png)

## What was found

1. **Ranking power held up.** On mature 36-month loans Gini moved from 0.32 to 0.36 in 2015 (Logistic Regression); 0.30 to 0.33 in 2015 (XGBoost). Across all loans the weakest year is 2017 (Logistic Regression, -8.1% against the benchmark; watch limit -10%). By quarter, these cross a limit: 2016Q3 Logistic Regression (-10.6%, AMBER), 2016Q3 XGBoost (-12.6%, AMBER), 2017Q2 XGBoost (-12.5%, AMBER). No verdict for 2018Q3, 2018Q4: fewer than 100 defaults.
2. **The score distribution is stable.** Highest yearly score PSI: 0.052 (watch 0.10, act 0.25).
3. **Risk is underestimated after 2014.** Mature 36-month loans, the only fair comparison:

| Issued | Loans | Model | Actual bad rate | Predicted | Actual / predicted | Status |
|---|---|---|---|---|---|---|
| Benchmark | 4,019 | Logistic Regression | 12.66% | 13.03% | 0.97 | GREEN |
| Benchmark | 4,019 | XGBoost | 12.66% | 12.93% | 0.98 | GREEN |
| 2015 | 16,808 | Logistic Regression | 14.69% | 12.03% | 1.22 | AMBER |
| 2015 | 16,808 | XGBoost | 14.69% | 11.80% | 1.25 | AMBER |
| 2016 (to 2016-01) | 1,368 | Logistic Regression | 15.06% | 11.54% | 1.30 | RED |
| 2016 (to 2016-01) | 1,368 | XGBoost | 15.06% | 11.19% | 1.35 | RED |

4. **Inputs past the red PSI limit:**
   - `mort_acc`: up to 0.79, but at most 0.05 among loans with a value. The change is in how often the field is filled in, and the exact size depends on the floor used for empty bins.
   - `revol_util`: up to 0.48 (2018).
   - On watch: `fico_range_high` (2018), `fico_range_low` (2018), `int_rate` (2015, 2018), `purpose` (2018).

## Recalibrate or rebuild?

- **Recalibrating Logistic Regression:** one shift learned on loans issued 2015-01 to 2015-06 moves the prediction for 2015-07 to 2016-01 from 11.7% to 14.2% (actual 14.6%). The ranking does not change.
- **Recalibrating XGBoost:** one shift learned on loans issued 2015-01 to 2015-06 moves the prediction for 2015-07 to 2016-01 from 11.5% to 14.1% (actual 14.6%). The ranking does not change.
- **Retraining** on the outcomes known at the start of each test year changes Gini by -0.010 (Logistic Regression, 2016), -0.009 (XGBoost, 2016), +0.005 (Logistic Regression, 2017), +0.025 (XGBoost, 2017).
- **The lender's price carries most of the signal.** On mature 36-month loans from 2015 the interest rate alone gives a Gini of 0.36, Logistic Regression 0.36, and 0.27 without `int_rate` and `installment`. Without them the actual / predicted ratio is 1.09 instead of 1.22, so part of the gap comes from relying on that price.

**Rebuild when** Gini falls more than 20% below the benchmark on a period with at least 100 defaults, or score PSI passes 0.25.

## Data quality

18 of 27 checks pass on 80,000 loans. Largest findings:

- `emp_length`, rule "No missing values": 4,669 rows fail (5.84%). Treatment: impute.
- `mort_acc`, rule "No missing values": 2,797 rows fail (3.50%). Treatment: impute.
- `revol_util`, rule "Utilisation at most 100%": 274 rows fail (0.34%). Treatment: keep, possible over-limit.
- `installment`, rule "Within 2% of the payment formula": 146 rows fail (0.18%). Treatment: keep, review.
- `funded_amnt`, rule "Funded in full": 123 rows fail (0.15%). Treatment: keep, review.

## Limits of this analysis

- The file ends in March 2019 and holds finished loans only. 60-month loans from 2014 on, including part of the training sample, and 36-month loans from February 2016 on had not all run their full term. Those that appear are the ones that ended early, so their bad rates are not comparable. Calibration of 60-month loans is untested.
- The recalibration test uses outcomes that came later than a real review would have had, so it shows the best case.
- PSI limits are a common rule of thumb. The Gini, calibration and minimum-default limits are choices made for this project.
- Rejected applicants are not in the data, so results describe approved loans only.
