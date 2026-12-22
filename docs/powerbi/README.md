# Build the monitoring page in Power BI

`monitoring_powerbi.xlsx` holds the same tables as `docs/data/monitoring_*.csv`, one named table per sheet. Power BI Desktop runs on Windows only. On a Mac, use Power BI in the browser (app.powerbi.com) with a work or school account.

## 1. Load

New report > Excel > choose `monitoring_powerbi.xlsx` > select all tables. No relationships are needed: each visual reads one table.

## 2. Measures

Create these in the table named in each comment.

```DAX
-- performance_year
Lowest Gini change % =
CALCULATE ( MIN ( performance_year[gini_change_pct] ), performance_year[period] <> "Benchmark" )

Highest score PSI =
CALCULATE ( MAX ( performance_year[score_psi] ), performance_year[period] <> "Benchmark" )

-- like_for_like
Highest actual / predicted =
CALCULATE ( MAX ( like_for_like[actual_to_predicted] ), like_for_like[period] <> "Benchmark" )

-- feature_psi
Inputs over the red limit =
CALCULATE ( DISTINCTCOUNT ( feature_psi[feature] ), feature_psi[status] = "RED" )
```

## 3. Visuals

| Visual | Table | Fields |
|---|---|---|
| 4 cards | | The four measures |
| Line chart, ranking power | `performance_year` | X `period`, Y `gini`, legend `model` |
| Clustered column, calibration | `like_for_like` | X `period`, Y `actual_pct` and `predicted_pct`, one model at a time with a `model` slicer |
| Clustered column, score stability | `performance_year` | X `period`, Y `score_psi`, legend `model`, constant lines at 0.10 and 0.25 |
| Matrix, input stability | `feature_psi` | Rows `feature`, columns `period`, values `psi`, background colour by rules: 0.10 and 0.25 |
| Table, value of the lender's price | `pricing_check` | `period`, `ranked_by`, `gini`, `actual_to_predicted` |
| Table, data quality | `data_quality` | `column`, `rule`, `failed`, `failed_pct`, `result`, filter `failed` > 0 |

For columns that are not measures, choose **Don't summarize** or **Average**, never Sum: adding Gini values or percentages has no meaning.

## 4. Check it

The page should show the same numbers as `docs/monitoring_dashboard.png`. The cards should match `docs/monitoring_summary.md`. The calibration chart here shows one model at a time; the image shows both.
