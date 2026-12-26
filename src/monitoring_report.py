"""Charts, Power BI workbook and written summary for the monitoring report.
Nothing here calculates a metric: it only presents the tables from monitoring.py."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from openpyxl.worksheet.table import Table, TableStyleInfo
from plotly.subplots import make_subplots

import monitoring as m

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Logistic Regression": "#257de0", "XGBoost": "#f47230", "Actual": "#191919"}
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
FONT = "Segoe UI, Helvetica, Arial, sans-serif"


def period_label(row) -> str:
    """'2016 (to 2016-03)' when only part of the year is mature."""
    partial = row.period != "Benchmark" and not row.last_issue_month.endswith("-12")
    return f"{row.period} (to {row.last_issue_month})" if partial else row.period


# ── Dashboard ───────────────────────────────────────────────────────────────

def dashboard(t: dict) -> go.Figure:
    perf, fair, fpsi = t["performance_year"], t["like_for_like"], t["feature_psi"]
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.12, vertical_spacing=0.17,
        subplot_titles=("<b>Gini by issue year, all finished loans: not comparable between years</b>",
                        "<b>Calibration: actual and predicted bad rate, mature 36-month loans</b>",
                        "<b>Score stability: PSI against the benchmark</b>",
                        "<b>Input stability: PSI by feature (watch 0.10, act 0.25)</b>"))

    # 1. Gini with its confidence interval
    for shift, (name, g) in zip((-0.06, 0.06), perf.groupby("model")):
        fig.add_trace(go.Scatter(
            x=[i + shift for i in range(len(g))], y=g["gini"], name=name, mode="lines+markers",
            line={"color": COLORS[name], "width": 2}, marker={"size": 9, "line": {"color": "white", "width": 2}},
            error_y={"type": "data", "symmetric": False, "array": g["gini_high"] - g["gini"],
                     "arrayminus": g["gini"] - g["gini_low"], "thickness": 1, "width": 3},
            customdata=g[["period", "loans", "gini_change_pct"]],
            hovertemplate="%{customdata[0]}: Gini %{y:.3f}<br>%{customdata[1]:,} loans, "
                          "%{customdata[2]:+.1f}% vs benchmark<extra>" + name + "</extra>"), row=1, col=1)
    labels = list(perf["period"].unique())
    fig.update_xaxes(tickvals=list(range(len(labels))), ticktext=labels, row=1, col=1)
    fig.update_yaxes(range=[0, 0.55], row=1, col=1)

    # 2. Actual against predicted, only where the comparison is fair
    names = {r.period: period_label(r) for r in fair.itertuples()}
    actual = fair.drop_duplicates("period")
    bars = [("Actual", actual["period"], actual["actual_pct"])]
    bars += [(n, g["period"], g["predicted_pct"]) for n, g in fair.groupby("model")]
    for name, years, values in bars:
        fig.add_trace(go.Bar(
            x=[names[y] for y in years], y=values, name=name if name == "Actual" else f"{name}, predicted",
            marker={"color": COLORS[name], "cornerradius": 4}, showlegend=name == "Actual",
            text=[f"{v:.1f}%" for v in values], textposition="outside", textfont={"color": INK},
            hovertemplate="%{x}: %{y:.2f}%<extra>" + name + "</extra>"), row=1, col=2)
    fig.update_yaxes(ticksuffix="%", range=[0, 20], row=1, col=2)

    # 3. Score PSI with its limits
    years = perf[perf["period"] != "Benchmark"]
    for name, g in years.groupby("model"):
        fig.add_trace(go.Bar(
            x=g["period"], y=g["score_psi"], name=name, showlegend=False,
            marker={"color": COLORS[name], "cornerradius": 4},
            hovertemplate="%{x}: PSI %{y:.3f}<extra>" + name + "</extra>"), row=2, col=1)
    for value, label in [(m.PSI_AMBER, "Watch 0.10"), (m.PSI_RED, "Act 0.25")]:
        fig.add_hline(y=value, line={"color": MUTED, "width": 1.5, "dash": "6px,4px"}, row=2, col=1,
                      annotation_text=label, annotation_position="top left", annotation_font_color=MUTED)
    fig.update_xaxes(type="category", row=2, col=1)
    fig.update_yaxes(range=[0, 0.30], row=2, col=1)

    # 4. Feature PSI, most changed at the top
    wide = fpsi.pivot(index="feature", columns="period", values="psi")
    wide = wide.loc[wide.max(axis=1).sort_values().index]
    fig.add_trace(go.Heatmap(
        z=wide.values, x=wide.columns, y=wide.index, zmin=0, zmax=0.5, colorscale=BLUES,
        texttemplate="%{z:.2f}", xgap=2, ygap=2, showscale=False,
        hovertemplate="%{y}, %{x}: PSI %{z:.3f}<extra></extra>"), row=2, col=2)
    fig.update_xaxes(type="category", row=2, col=2)

    fig.update_layout(
        title={"text": "<b>Credit Risk Model Monitoring</b><br><span style='font-size:14px;color:#666666'>"
                       "Models trained on Lending Club loans issued up to 2014, then frozen and measured on 2015 to 2018.<br>"
                       "Only the calibration chart compares like with like. In the others, 60-month loans from November 2013 and "
                       "36-month loans from November 2015 had not all run their full term.</span>",
               "x": 0.02, "y": 0.97, "font": {"size": 24}},
        font={"family": FONT, "color": INK, "size": 13}, paper_bgcolor="white", plot_bgcolor="white",
        width=1500, height=1000, margin={"l": 60, "r": 40, "t": 180, "b": 80}, barmode="group", bargap=0.45,
        bargroupgap=0.06, legend={"orientation": "h", "x": 0, "y": 1.045, "yanchor": "bottom"})
    fig.add_annotation(text="mort_acc: the field is empty before 2012. Among loans with a value its PSI is at most "
                            f"{fpsi.loc[fpsi['feature'] == 'mort_acc', 'psi_values_only'].max():.2f}.",
                       xref="paper", yref="paper", x=1, y=-0.075, xanchor="right", showarrow=False,
                       font={"size": 12, "color": MUTED})
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    return fig


def save_dashboard(tables: dict, out) -> None:
    fig = dashboard(tables)
    fig.write_html(out / "monitoring_dashboard.html", include_plotlyjs="cdn")
    print("[OK] monitoring_dashboard.html")
    try:
        fig.write_image(out / "monitoring_dashboard.png", scale=2)
        print("[OK] monitoring_dashboard.png")
    except Exception as e:                       # kaleido needs Chrome
        print(f"[SKIP] PNG not saved ({type(e).__name__}: {e})")


# ── Power BI ────────────────────────────────────────────────────────────────

def full_file_tables(data: Path) -> dict:
    """The yearly results on the full loan file, saved by basel_rules.py, for the second Power BI page."""
    years, issued = (pd.read_csv(data / f"basel_{name}.csv", dtype={"year": str, "loans_issued": str}) for name in ("years", "issue_years"))
    years, issued = (t[t["model"] == "With the lender's price"] for t in (years, issued))
    return {
        "full_book_years": pd.DataFrame({
            "Year": years["year"], "Loans on the book": years["loans"], "Defaults": years["defaults"],
            "Predicted (%)": (100 * years["pd"]).round(2), "Actual (%)": (100 * years["actual"]).round(2)}),
        "full_issue_years": pd.DataFrame({
            "Loans issued": issued["loans_issued"], "Loans": issued["loans"], "Defaults in 12 months": issued["defaults_12m"],
            "Gini": issued["gini"].round(4), "Gini, interest rate alone": issued["gini_rate_alone"].round(4),
            "Score PSI": issued["score_psi"].round(4)})}


def save_powerbi_workbook(tables: dict, folder) -> None:
    """One Excel table per sheet: Power BI on the web only imports named tables."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "monitoring_powerbi.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            ref = f"A1:{sheet.cell(1, table.shape[1]).column_letter}{len(table) + 1}"
            excel_table = Table(displayName=name, ref=ref)
            excel_table.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=True)
            sheet.add_table(excel_table)
            for i, col in enumerate(table.columns, 1):
                sheet.column_dimensions[sheet.cell(1, i).column_letter].width = max(12, len(str(col)) + 2)
    print("[OK] powerbi/monitoring_powerbi.xlsx")


# ── Written summary ─────────────────────────────────────────────────────────

def decide(t: dict) -> tuple:
    """Turn the traffic lights into one action. Returns (action, reason)."""
    perf = t["performance_year"][t["performance_year"]["period"] != "Benchmark"]
    fair = t["like_for_like"][t["like_for_like"]["period"] != "Benchmark"]
    lights = pd.concat([perf["gini_status"], perf["psi_status"], fair["gini_status"]])
    if (lights == "RED").any():
        return "Rebuild the model", "ranking power or the score distribution crossed a red limit"
    off = fair[fair["calibration_status"].isin(["AMBER", "RED"])]
    if len(off):
        side = "too few" if (off["actual_to_predicted"] > 1).all() else \
               "too many" if (off["actual_to_predicted"] < 1).all() else "the wrong number of"
        return "Recalibrate, no rebuild yet", f"the models still rank loans well enough, but they predict {side} defaults"
    judged = {"GREEN", "AMBER", "RED"}
    if not (set(fair["gini_status"]) & judged and set(fair["calibration_status"]) & judged):
        return "Not enough data for a verdict", "too few mature loans or defaults to judge ranking and calibration"
    if (lights == "AMBER").any():
        return "Keep the model and review sooner", "at least one check is on watch"
    return "Keep monitoring", "every check is inside its limits"


def _ranking_text(t: dict) -> str:
    perf, fair, quarters = t["performance_year"], t["like_for_like"], t["performance_quarter"]
    live = perf[perf["period"] != "Benchmark"]
    worst = live.loc[live["gini_change_pct"].idxmin()]
    lights = set(live["gini_status"]) | set(fair["gini_status"])
    verdict = "fell past the red limit" if "RED" in lights else "is on watch" if "AMBER" in lights else \
              "held up" if "GREEN" in set(fair.loc[fair["period"] != "Benchmark", "gini_status"]) else "cannot be judged"
    text = [f"**Ranking power {verdict}.** On mature 36-month loans Gini moved from "]
    text.append("; ".join(f"{g['gini'].iloc[0]:.2f} to {g['gini'].iloc[1]:.2f} in {g['period'].iloc[1]} ({name})"
                          for name, g in fair.groupby("model")))
    text.append(f". Across all finished loans the weakest year is {worst['period']} ({worst['model']}, "
                f"{worst['gini_change_pct']:+.1f}% against the benchmark), but those figures mix terms and loans that ended early, "
                "so they are not comparable and get no verdict.")
    flagged = quarters[quarters["gini_status"].isin(["AMBER", "RED"])]
    if len(flagged):
        text.append(" By quarter, these cross a limit: " + ", ".join(
            f"{r.period} {r.model} (Gini {r.fair_gini:.2f}, {r.gini_status})" for r in flagged.itertuples()) + ".")
    few = sorted(quarters.loc[quarters["gini_status"] == "TOO FEW", "period"].unique())
    if few:
        text.append(f" No verdict for {', '.join(few)}: fewer than {m.MIN_DEFAULTS} defaults among mature 36-month loans.")
    return "".join(text)


def _input_lines(fpsi: pd.DataFrame) -> list:
    red, lines = fpsi[fpsi["status"] == "RED"], []
    for f, g in red.groupby("feature"):
        values_only = g["psi_values_only"].max()
        if g["psi_values_only"].notna().all() and values_only < m.PSI_AMBER:
            lines.append(f"   - `{f}`: up to {g['psi'].max():.2f}, but at most {values_only:.2f} among loans with a value. The change is "
                         "in how often the field is filled in, and the exact size depends on the floor used for empty bins.")
        else:
            lines.append(f"   - `{f}`: up to {g['psi'].max():.2f} ({', '.join(g['period'])}).")
    amber = fpsi[(fpsi["status"] == "AMBER") & ~fpsi["feature"].isin(red["feature"])]
    if len(amber):
        lines.append("   - On watch: " + ", ".join(f"`{f}` ({', '.join(g['period'])})" for f, g in amber.groupby("feature")) + ".")
    return lines or ["   - None."]


def calibration_heading(later: pd.DataFrame) -> str:
    ratio = later.loc[later["calibration_status"].isin(["GREEN", "AMBER", "RED"]), "actual_to_predicted"]
    if ratio.empty:
        return "Too few defaults to compare predicted and actual rates"
    if (ratio > 1 + m.CAL_AMBER).any():
        return "Risk is underestimated after 2014"
    return "Risk is overestimated after 2014" if (ratio < 1 - m.CAL_AMBER).any() else "Predicted and actual default rates agree"


def write_summary(t: dict, path) -> None:
    perf, fair, dq = t["performance_year"], t["like_for_like"], t["data_quality"]
    action, reason = decide(t)
    top_psi = perf["score_psi"].max()
    later = fair[fair["period"] != "Benchmark"]
    calibration = calibration_heading(later)
    issues = dq[dq["failed"] > 0].sort_values("failed", ascending=False)

    lines = [
        "# Model monitoring summary", "",
        "_Written by `src/run_monitoring.py`. Every number comes from `docs/data/monitoring_*.csv`._", "",
        f"**Recommendation: {action}.** Reason: {reason}.", "",
        "![Monitoring dashboard](monitoring_dashboard.png)", "",
        "## What was found", "",
        "1. " + _ranking_text(t),
        f"2. **The score distribution {'is stable' if top_psi < m.PSI_AMBER else 'has shifted'}.** Highest yearly score PSI: "
        f"{top_psi:.3f} (watch {m.PSI_AMBER:.2f}, act {m.PSI_RED:.2f}).",
        f"3. **{calibration}.** Mature 36-month loans, the only fair comparison:", "",
        "| Issued | Loans | Model | Actual bad rate | Predicted | Actual / predicted | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [f"| {period_label(r)} | {r.loans:,} | {r.model} | {r.actual_pct:.2f}% | {r.predicted_pct:.2f}% | "
              f"{r.actual_to_predicted:.2f} | {r.calibration_status} |" for r in fair.itertuples()]
    lines += ["", "4. **Inputs past the red PSI limit:**"] + _input_lines(t["feature_psi"])

    lines += ["", "## Recalibrate or rebuild?", ""]
    for r in t["recalibration"].itertuples():
        lines.append(f"- **Recalibrating {r.model}:** one shift learned on loans issued {r.fit_loans_issued} moves the prediction for "
                     f"{r.test_loans_issued} from {r.predicted_before_pct:.1f}% to {r.predicted_after_pct:.1f}% "
                     f"(actual {r.actual_pct:.1f}%). The ranking does not change.")
        bands = t["recalibration_bands"][t["recalibration_bands"]["model"] == r.model]
        low, high = bands.iloc[0], bands.iloc[-1]
        lines.append(f"  - The average hides the risk groups. Lowest-risk fifth: {low.predicted_before_pct:.1f}% before, "
                     f"{low.predicted_after_shift_pct:.1f}% after the shift, {low.predicted_after_slope_pct:.1f}% with a slope as well, "
                     f"{low.actual_pct:.1f}% actual. Highest-risk fifth: {high.predicted_before_pct:.1f}%, "
                     f"{high.predicted_after_shift_pct:.1f}%, {high.predicted_after_slope_pct:.1f}%, {high.actual_pct:.1f}% actual.")
    checks = "; ".join(f"{r.case.lower()}: {r.predicted_before_pct:.1f}% to {r.predicted_after_pct:.1f}%, actual {r.actual_pct:.1f}%"
                       for r in t["recalibration_check"].itertuples() if r.model == "Logistic Regression")
    lines.append(f"- **Does it depend on the choices made?** Logistic Regression, {checks}.")
    for r in t["retraining"].itertuples():
        clear = r.gain_all_low > 0 or r.gain_all_high < 0
        lines.append(f"- **Retraining {r.model}** with the 2015-01 to 2015-06 loans added, tested on the same {r.test_loans:,} loans: Gini "
                     f"{r.gini_frozen:.3f} to {r.gini_all:.3f}, a change of {r.gain_all:+.3f} (95% interval {r.gain_all_low:+.3f} to "
                     f"{r.gain_all_high:+.3f}, {'clear' if clear else 'not clear'}). Best case, with outcomes that came later. "
                     f"With only the outcomes known then: {r.gain_known:+.3f} ({r.gain_known_low:+.3f} to {r.gain_known_high:+.3f}).")
    check = t["pricing_check"][t["pricing_check"]["period"] == "2015"].set_index("ranked_by")
    borrower = "Logistic Regression, no lender-set inputs"
    lines.append(f"- **The lender's price carries most of the signal.** On mature 36-month loans from 2015 the interest rate alone gives a Gini of "
                 f"{check.loc['Interest rate alone', 'gini']:.2f}, Logistic Regression {check.loc['Logistic Regression', 'gini']:.2f}, and "
                 f"{check.loc[borrower, 'gini']:.2f} without `int_rate` and `installment`. Without them the actual / predicted ratio is "
                 f"{check.loc[borrower, 'actual_to_predicted']:.2f} instead of {check.loc['Logistic Regression', 'actual_to_predicted']:.2f}, "
                 f"but the riskiest fifth is then predicted at {check.loc[borrower, 'top_fifth_predicted_pct']:.1f}% instead of "
                 f"{check.loc['Logistic Regression', 'top_fifth_predicted_pct']:.1f}%, against {check.loc[borrower, 'top_fifth_actual_pct']:.1f}% "
                 "actual. So the price can explain part of the average gap, not the gap among the riskiest loans.")
    lines += [
        "", f"**Rebuild when** Gini falls more than {100 * m.GINI_DROP_RED:.0f}% below the benchmark on a period with at least "
        f"{m.MIN_DEFAULTS} defaults, or score PSI passes {m.PSI_RED:.2f}.", "",
        "## Data quality", "",
        f"{(dq['failed'] == 0).sum()} of {len(dq)} checks pass on {dq['rows_checked'].iloc[0]:,} loans. Largest findings:", ""]
    lines += [f"- `{r.column}`, rule \"{r.rule}\": {r.failed:,} rows fail ({r.failed_pct:.2f}%). Treatment: {r.treatment.lower()}."
              for r in issues.head(5).itertuples()]
    lines += [
        "", "## Limits of this analysis", "",
        "- The file ends in March 2019 and holds finished loans only. 60-month loans from November 2013 on "
        "and 36-month loans from November 2015 on had not all run their full term. Those that appear are the ones that ended early, "
        "so their bad rates are not comparable. Calibration of 60-month loans is untested.",
        "- The recalibration test uses outcomes that came later than a real review would have had, so it shows the best case. "
        "On the full loan book, setting the default rates again every year did not close the gap in 2016 to 2018: see [basel_rules.md](basel_rules.md).",
        "- PSI limits are a common rule of thumb. The Gini, calibration and minimum-default limits are choices made for this project.",
        "- Rejected applicants are not in the data, so results describe approved loans only.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] {path.name}")
