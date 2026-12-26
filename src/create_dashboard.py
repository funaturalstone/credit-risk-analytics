"""
Credit Risk Analytics dashboard: one page that reads top to bottom.

Outputs
- docs/dashboard.html  interactive version (hover any mark for its numbers)
- docs/dashboard.png   image for the README (needs Google Chrome or Chromium)

Run from the repo root:  python src/create_dashboard.py
Reads docs/data/, written by src/run_monitoring.py, src/model_choice.py and src/fair_test.py.
"""

import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

import pandas as pd

DATA, MODEL = "docs/data", "Logistic Regression"


def saved(name, only_model=True):
    t = pd.read_csv(f"{DATA}/{name}.csv")
    return t[t["model"] == MODEL].reset_index(drop=True) if only_model else t


fair = saved("monitoring_like_for_like")                # 36-month loans that had time to finish
fix = saved("monitoring_recalibration").iloc[0]
bands = saved("monitoring_recalibration_bands")          # 1 = safest fifth, 5 = riskiest
yearly = saved("monitoring_performance_year")
splits = saved("cash_splits", False)                    # first cash test: random split of all loans
fair_cash = saved("cash_fair_test", False)              # second cash test: loans with time to finish
grades_all, grades = saved("grade_summary", False), saved("grade_finished", False)
first_gain = splits[MODEL].mean() - splits["Approve everyone"].mean()
fair_gain = fair_cash.groupby("Cost_per_Dollar_Lent")["Gain"].mean()

BLUE, BLUE_SOFT, RED, ORANGE = "#257de0", "#84b9f3", "#dc3c3d", "#f47230"
GRAY, INK, INK2, GRID, AXIS = "#b4b8bf", "#191919", "#5c5f66", "#e7e7e7", "#c2c2c2"
W, H = 536, 268                                   # drawing area of every chart


def money(v):
    return f"-${-v:,.0f}" if round(v) < 0 else f"${v:,.0f}"


def text(x, y, s, size=14, fill=INK, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1, dash=""):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')


def bar(x, y, w, h, color, tip, end):
    """Bar with 4px rounded corners on the data end only (end = right, top or bottom)."""
    r = min(4, w / 2, h / 2)
    d = {
        "right": f"M{x},{y}h{w - r}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r}a{r},{r} 0 0 1 {-r},{r}h{-(w - r)}z",
        "top": f"M{x},{y + h}v{-(h - r)}a{r},{r} 0 0 1 {r},{-r}h{w - 2 * r}a{r},{r} 0 0 1 {r},{r}v{h - r}z",
        "bottom": f"M{x},{y}v{h - r}a{r},{r} 0 0 0 {r},{r}h{w - 2 * r}a{r},{r} 0 0 0 {r},{-r}v{-(h - r)}z",
    }[end]
    return f'<path class="mark" d="{d}" fill="{color}" data-tip="{escape(tip)}"/>'


def svg(body, label):
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(label)}">{"".join(body)}</svg>'


def card(title, note, chart, legend=""):
    return f'<section class="card"><h2>{title}</h2><p class="note">{note}</p>{legend}{chart}</section>'


def legend(*items):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{escape(n)}</span>' for c, n in items) + "</div>"


def columns(groups, series, top, fmt, label, note=None):
    """Grouped columns. groups: names. series: (name, color, values). Labels sit above every column."""
    y0, y1, step = H - 30, 26, W / len(groups)
    w = min(58, (step - 26) / len(series) - 4)
    out = []
    for i, g in enumerate(groups):
        left = i * step + (step - len(series) * (w + 4) + 4) / 2
        for j, (name, color, values) in enumerate(series):
            h, x = values[i] / top * (y0 - y1), left + j * (w + 4)
            out += [bar(x, y0 - h, w, h, color, f"{g}, {name.lower()}: {fmt(values[i])}", "top"),
                    text(x + w / 2, y0 - h - 8, fmt(values[i]), 14, anchor="middle", weight=600)]
        out.append(text(i * step + step / 2, H - 8, g, 13, INK2, "middle"))
    out.append(line(0, y0, W, y0, AXIS))
    return svg(out, label)


def pct(v):
    return f"{v:.1f}%"


# ── 1. Did predictions keep up with actual defaults? ────────────
def chart_calibration():
    return columns(["Held-out loans to 2014", "Issued January to October 2015"],
                   [("Predicted", BLUE, fair["predicted_pct"]), ("Actual", ORANGE, fair["actual_pct"])], 16, pct,
                   "Predicted and actual default rate, 36-month loans with time to finish")


# ── 2. What one adjustment does ─────────────────────────────────
def chart_risk_groups():
    values = {k: [fix[k], bands.iloc[0][k], bands.iloc[-1][k]] for k in ("predicted_before_pct", "actual_pct")}
    after = [fix["predicted_after_pct"], bands.iloc[0]["predicted_after_shift_pct"], bands.iloc[-1]["predicted_after_shift_pct"]]
    return columns(["All loans", "Safest fifth", "Riskiest fifth"],
                   [("Predicted before", GRAY, values["predicted_before_pct"]), ("Predicted after", BLUE, after),
                    ("Actual", ORANGE, values["actual_pct"])], 30, pct,
                   "Default rate predicted before and after recalibration, against actual, by risk group")


# ── 3. and 4. One measure by issue year, with its limits ────────
def chart_by_year(column, top, limits, digits, label, low=None, high=None):
    x0, x1, y0, y1 = 44, W - 16, H - 30, 14
    X, Y = lambda i: x0 + 40 + i * (x1 - x0 - 80) / (len(rows) - 1), lambda v: y0 - v / top * (y0 - y1)
    rows, out = yearly if low else yearly[yearly["period"] != "Benchmark"], []
    for k in range(4):
        v = top * k / 3
        out += [line(x0, Y(v), x1, Y(v), AXIS if k == 0 else GRID), text(x0 - 8, Y(v) + 5, f"{v:.{digits}f}".rstrip("0").rstrip(".") or "0", 13, INK2, "end")]
    for v, name in limits:
        out += [line(x0, Y(v), x1, Y(v), INK2, 1.5, "6 4"), text(x1, Y(v) - 7, name, 13, INK2, "end")]
    pts = [(X(i), Y(v)) for i, v in enumerate(rows[column])]
    out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
    for (x, y), (_, r) in zip(pts, rows.iterrows()):
        if low:
            out.append(line(x, Y(r[low]), x, Y(r[high]), BLUE, 1.5))
        name = "To 2014" if r["period"] == "Benchmark" else r["period"]
        out += [f'<circle class="mark" cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{BLUE}" stroke="#fff" stroke-width="2" '
                f'data-tip="{name}: {r[column]:.3f} on {r["loans"]:,} loans"/>',
                text(x + (11 if low else -4), y + (18 if low else -12), f"{r[column]:.2f}", 14, weight=600), text(x, H - 8, name, 13, INK2, "middle")]
    return svg(out, label)


# ── 5. The approval cutoff, first test against fair test ────────
def chart_cash():
    rows = [("First test: all loans, random split", first_gain, GRAY),
            ("Fair test: loans with time to finish", fair_gain[0], BLUE), ("Fair test, funding cost 6%", fair_gain[0.06], BLUE)]
    out, scale = [], (W - 70) / first_gain
    for i, (name, v, color) in enumerate(rows):
        y = 24 + i * 84
        out += [text(0, y, name, 14), bar(0, y + 12, max(v * scale, 3), 26, color, f"{name}: {money(v)} per application", "right"),
                text(max(v * scale, 3) + 8, y + 31, f"+{money(v)}", 15, weight=600)]
    return svg(out, "Extra cash per application from the model, against approving everyone")


# ── 6. Grades, all loans against loans with time to finish ──────
def chart_grades():
    step, zero, scale = W / 7, 152, 0.075
    out = []
    for i, g in enumerate(grades["grade"]):
        for j, (t, color, name) in enumerate([(grades_all, GRAY, "all loans"), (grades, BLUE, "36-month loans with time to finish")]):
            r = t.set_index("grade").loc[g]
            v, x = r["Net_per_Loan"], i * step + 4 + j * 35
            h = abs(v) * scale
            out += [bar(x, zero - h if v >= 0 else zero, 31, h, color, f"Grade {g}, {name}: {money(v)} per loan, {r['Loans']:,.0f} loans",
                        "top" if v >= 0 else "bottom"),
                    text(x + 15.5, zero - h - 7 if v >= 0 else zero + h + 15, money(v).replace("$", ""), 12, anchor="middle", weight=600)]
        out.append(text(i * step + 37, H - 6, f"Grade {g}", 13, INK2, "middle"))
    out.append(line(0, zero, W, zero, AXIS))
    return svg(out, "Cash per loan by grade, all loans against loans with time to finish")


def page():
    tiles = [
        ("Default rate, newer loans", pct(fix["actual_pct"]), f"{pct(fix['predicted_before_pct'])} was predicted", "hero"),
        ("After one adjustment", pct(fix["predicted_after_pct"]), "predicted for the same loans", ""),
        ("Gini on 2015 loans (ranking)", f"{fair.loc[1, 'gini']:.2f}", f"{fair.loc[0, 'gini']:.2f} on 36-month loans to 2014", ""),
        ("Highest score shift (PSI)", f"{yearly['score_psi'].max():.2f}", "watch from 0.10, act from 0.25", ""),
    ]
    tiles = "".join(f'<div class="tile {c}"><span>{a}</span><b>{b}</b><small>{d}</small></div>' for a, b, d, c in tiles)
    pair = legend((BLUE, "Predicted"), (ORANGE, "Actual"))
    cards = "".join([
        card("From 2015, more loans defaulted than predicted", "Default rate, 36-month loans that had time to finish", chart_calibration(), pair),
        card("One adjustment fixes the average, not every group", "Learned on January to June 2015 loans, tested on July to October 2015", chart_risk_groups(), legend((GRAY, "Predicted before"), (BLUE, "Predicted after"), (ORANGE, "Actual"))),
        card("Gini by year mixes loans that cannot be compared", "All finished loans, 95% interval. Later years hold mostly loans that ended early",
             chart_by_year("gini", 0.6, [], 2, "Gini by issue year", "gini_low", "gini_high")),
        card("The mix of scores has barely moved", "Score PSI against loans issued to 2014, all loans",
             chart_by_year("score_psi", 0.3, [(0.10, "Watch 0.10"), (0.25, "Act 0.25")], 2, "Score PSI by issue year")),
        card("Rejecting risky loans earned nothing extra in a fair test", "Extra cash per application, model cutoff against approving everyone", chart_cash()),
        card("Grades E to G only looked like losers", "Cash per loan in dollars, before funding costs", chart_grades(),
             legend((GRAY, "All loans"), (BLUE, "36-month loans with time to finish"))),
    ])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Credit Risk Analytics Dashboard</title><style>
:root{{color-scheme:light}}*{{box-sizing:border-box;margin:0}}
body{{background:#f4f5f7;color:{INK};font:15px/1.45 system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}}
main{{max-width:1240px;margin:auto;padding:32px 32px 26px}}
.kicker{{color:{INK2};font-size:15px}}h1{{font-size:32px;line-height:1.2;letter-spacing:-.015em;margin:4px 0 22px;text-wrap:balance}}
.tiles{{display:grid;grid-template-columns:1.35fr 1fr 1fr 1fr;gap:16px;margin-bottom:16px}}
.tile,.card{{background:#fff;border:1px solid rgba(11,11,11,.09);border-radius:10px}}
.tile{{padding:16px 20px;display:flex;flex-direction:column}}.tile span{{font-size:15px;font-weight:600}}
.tile b{{font-size:36px;line-height:1.25;font-weight:650;letter-spacing:-.02em;margin-top:auto}}.tile small{{font-size:14px;color:{INK2}}}
.hero{{background:#0e3d7e;color:#fff;border-color:#0e3d7e}}.hero b{{font-size:52px;line-height:1.1}}.hero small{{color:#cce3fd}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.card{{padding:20px 24px 18px;display:flex;flex-direction:column}}
h2{{font-size:19px;line-height:1.3;letter-spacing:-.005em}}.note{{color:{INK2};font-size:14px;margin-bottom:14px}}
.legend{{display:flex;gap:18px;font-size:14px;color:{INK2};margin:-4px 0 8px}}.legend i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px}}
svg{{display:block;width:100%;height:auto;margin-top:auto;font-family:inherit}}.mark:hover{{opacity:.82}}
footer{{color:{INK2};font-size:14px;margin-top:18px}}
#tip{{position:fixed;pointer-events:none;background:{INK};color:#fff;font-size:13px;padding:6px 10px;border-radius:6px;max-width:280px;opacity:0}}
@media(max-width:860px){{main{{padding:20px 16px}}.tiles{{grid-template-columns:1fr 1fr}}.grid{{grid-template-columns:minmax(0,1fr)}}h1{{font-size:25px}}}}
</style></head><body><main>
<p class="kicker">Credit Risk Analytics, 80,000 Lending Club loans</p>
<h1>The model still ranks borrowers well, but it predicts too few defaults</h1>
<div class="tiles">{tiles}</div><div class="grid">{cards}</div>
<footer>Logistic Regression trained on loans issued up to 2014 that had time to finish, then frozen. The file holds finished loans only, so a loan issued late is in it only if it ended early. That makes late loans look worse than they are, and it is why the first cash test was wrong. In the two charts by year, most loans from 2016 on had not run their full term. The adjustment uses outcomes that came later than a real review would have had, so it shows the best case. Cash is all payments received minus the amount lent.</footer>
</main><div id="tip"></div><script>
const tip=document.getElementById('tip');
addEventListener('pointermove',e=>{{const t=e.target.dataset&&e.target.dataset.tip;tip.style.opacity=t?1:0;if(!t)return;
tip.textContent=t;tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.max(8,e.clientY-tip.offsetHeight-12)+'px'}});
</script></body></html>
"""


def save_png(html_path, png_path, width=1240, height=1700):
    chrome = next((c for c in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                               shutil.which("google-chrome"), shutil.which("chromium")] if c and Path(c).exists()), None)
    if not chrome:
        return print("Chrome not found: docs/dashboard.png was not updated")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}",
                        "--force-device-scale-factor=2", f"--window-size={width},{height}",
                        f"--screenshot={Path(png_path).resolve()}", Path(html_path).resolve().as_uri()],
                       check=True, capture_output=True, timeout=60)
    # Cut the empty page below the footer
    from PIL import Image, ImageChops
    img = Image.open(png_path).convert("RGB")
    box = ImageChops.difference(img, Image.new("RGB", img.size, img.getpixel((2, 2)))).getbbox()
    img.crop((0, 0, img.width, min(img.height, box[3] + 52))).save(png_path, optimize=True)


if __name__ == "__main__":
    Path("docs/dashboard.html").write_text(page(), encoding="utf-8")
    save_png("docs/dashboard.html", "docs/dashboard.png")
    print("Saved docs/dashboard.html and docs/dashboard.png")
