"""
Credit Risk Analytics dashboard: one page that reads top to bottom.

Outputs
- docs/dashboard.html  interactive version (hover any mark for its numbers)
- docs/dashboard.png   image for the README (needs Google Chrome or Chromium)

Run from the repo root:  python src/create_dashboard.py
Reads docs/data/, written by src/model_choice.py.
"""

import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

import pandas as pd

DATA = "docs/data"
rules = pd.read_csv(f"{DATA}/cash_rules.csv").set_index("Rule")         # one split: counts and rates
splits = pd.read_csv(f"{DATA}/cash_splits.csv").set_index("Seed")       # 20 other splits: cash per application
funding = pd.read_csv(f"{DATA}/cash_funding_cost.csv")
curve = pd.read_csv(f"{DATA}/cash_curve.csv")
grades = pd.read_csv(f"{DATA}/grade_summary.csv")
average = splits.mean()

BLUE, BLUE_SOFT, RED, ORANGE = "#257de0", "#84b9f3", "#dc3c3d", "#f47230"
GRAY, INK, INK2, GRID, AXIS = "#b4b8bf", "#191919", "#5c5f66", "#e7e7e7", "#c2c2c2"
W, H = 536, 268                                   # drawing area of every chart

CHOSEN = "Logistic Regression"                    # a little less cash than XGBoost, easier to explain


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


# ── 1. Every rule, averaged over 20 random splits ───────────────
def chart_strategies():
    rows = [("XGBoost", "XGBoost", BLUE_SOFT), ("Logistic Regression", CHOSEN, BLUE),
            ("Same, no interest rate", "Logistic Regression, no lender price", BLUE_SOFT),
            ("Interest rate alone", "Interest rate alone", GRAY), ("FICO score alone", "FICO score alone", GRAY),
            ("Approve everyone", "Approve everyone", GRAY)]
    x0, out = 176, []
    scale = (W - x0 - 54) / average.max()
    for i, (label, key, color) in enumerate(rows):
        y, v = 4 + i * 43, average[key]
        out += [text(x0 - 12, y + 17, label, anchor="end", weight=600 if key == CHOSEN else 400),
                bar(x0, y, v * scale, 24, color, f"{label}: {money(v)} on average, from {money(splits[key].min())} "
                    f"to {money(splits[key].max())} across the 20 splits", "right"),
                text(x0 + v * scale + 8, y + 17, money(v), 15, weight=600)]
    out.append(line(x0, 0, x0, H - 14, AXIS))
    return svg(out, "Average cash per application by approval rule, 20 random splits")


# ── 2. Where the cutoff comes from ──────────────────────────────
def chart_threshold():
    x0, x1, y0, y1 = 48, W - 12, H - 46, 22
    X, Y = lambda t: x0 + t * (x1 - x0), lambda v: y0 - v / 660 * (y0 - y1)
    out = []
    for v in (0, 200, 400, 600):
        out += [line(x0, Y(v), x1, Y(v), AXIS if v == 0 else GRID), text(x0 - 8, Y(v) + 5, money(v), 13, INK2, "end")]
    for t in (0, .2, .4, .6, .8, 1):
        out.append(text(X(t), y0 + 20, f"{t:g}", 13, INK2, "middle"))
    out.append(text((x0 + x1) / 2, H - 6, "Reject when predicted default risk is at or above this cutoff", 13, INK2, "middle"))
    pts = [(X(t), Y(v)) for t, v in zip(curve["Cutoff"], curve["Cash_per_Application"])]
    path = "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    out += [f'<path d="{path}L{pts[-1][0]:.1f},{y0}L{pts[0][0]:.1f},{y0}z" fill="{BLUE}" opacity=".10"/>',
            f'<path d="{path}" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-linejoin="round"/>']
    for (x, _), t, v in zip(pts, curve["Cutoff"], curve["Cash_per_Application"]):
        out.append(f'<rect x="{x - 1.3:.1f}" y="{y1}" width="2.6" height="{y0 - y1}" fill="transparent" '
                   f'data-tip="Cutoff {t:.2f}: {money(v)} per application"/>')
    b = curve["Cash_per_Application"].idxmax()
    t, v = curve.loc[b, "Cutoff"], curve.loc[b, "Cash_per_Application"]
    out += [line(X(t), Y(v), X(t), y0, INK2, 1.5, "6 4"),
            f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="6" fill="{BLUE}" stroke="#fff" stroke-width="2"/>',
            text(X(t) + 14, Y(v) - 2, f"Best cutoff {t:.2f}: {money(v)}", 14, weight=600),
            text(X(.985), Y(curve['Cash_per_Application'].iloc[-1]) + 20, f"Approve everyone: {money(curve['Cash_per_Application'].iloc[-1])}", 13, INK2, "end")]
    return svg(out, "Cash per application at every cutoff, validation loans")


# ── 3. Profit by grade ──────────────────────────────────────────
def chart_grades():
    x0, step, zero, scale = 8, (W - 16) / 7, 110, 0.105
    out = []
    for i, r in grades.iterrows():
        v, x = r["Net_per_Loan"], x0 + i * step + (step - 40) / 2
        h, up = abs(v) * scale, v >= 0
        out += [bar(x, zero - h if up else zero, 40, h, BLUE if up else RED,
                    f"Grade {r['grade']}: {money(v)} per loan, {r['Loans']:,.0f} loans", "top" if up else "bottom"),
                text(x + 20, zero - h - 8 if up else zero + h + 18, money(v), 14, anchor="middle", weight=600),
                text(x + 20, H - 6, f"Grade {r['grade']}", 13, INK2, "middle")]
    out.append(line(x0, zero, W - 8, zero, AXIS))
    return svg(out, "Average profit or loss per loan by grade")


# ── 4. Why: default rate against interest rate ──────────────────
def chart_rates():
    x0, x1, y0, y1 = 44, W - 58, H - 28, 12
    X, Y = lambda i: x0 + 20 + i * (x1 - x0 - 40) / 6, lambda v: y0 - v / 50 * (y0 - y1)
    out = []
    for v in range(0, 51, 10):
        out += [line(x0, Y(v), x1, Y(v), AXIS if v == 0 else GRID), text(x0 - 8, Y(v) + 5, f"{v}%", 13, INK2, "end")]
    for col, k, color, name in [("Default_Rate", 100, ORANGE, "Default rate"), ("Interest_Rate", 1, BLUE, "Interest rate")]:
        vals = grades[col] * k
        out.append(f'<polyline points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))}" '
                   f'fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        for i, v in enumerate(vals):
            out.append(f'<circle class="mark" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="5.5" fill="{color}" stroke="#fff" '
                       f'stroke-width="2" data-tip="Grade {grades["grade"][i]}: {name.lower()} {v:.1f}%"/>')
        out.append(text(X(6) + 13, Y(vals.iloc[-1]) + 5, f"{vals.iloc[-1]:.1f}%", 14, weight=600))
    for i, g in enumerate(grades["grade"]):
        out.append(text(X(i), H - 6, f"Grade {g}" if i in (0, 6) else g, 13, INK2, "middle"))
    return svg(out, "Default rate and average interest rate by grade")


# ── 5. What the rule did to the test loans ──────────────────────
def chart_outcomes():
    everyone, m = rules.loc["Approve everyone"], rules.loc[CHOSEN]
    total, x0, full = everyone["Approved_Repaid"] + everyone["Approved_Defaulted"], 0, W
    repaid, defaulted = m["Approved_Repaid"], m["Approved_Defaulted"]
    rows = [("Approved", repaid, defaulted, "repaid and earned interest", "defaulted: the costly mistake"),
            ("Rejected", everyone["Approved_Repaid"] - repaid, everyone["Approved_Defaulted"] - defaulted, "would have repaid: missed profit", "would have defaulted: loss avoided")]
    out = []
    for i, (name, good, bad, good_txt, bad_txt) in enumerate(rows):
        y, n = 24 + i * 136, good + bad
        out += [text(0, y, f"{name} {n:,.0f} loans", 15, weight=600),
                text(W, y, f"{bad / n:.1%} default rate", 14, INK2, "end")]
        w_good = (full - 2) * good / n
        for x, w, v, color, desc in [(x0, w_good, good, BLUE, good_txt), (x0 + w_good + 2, full - 2 - w_good, bad, ORANGE, bad_txt)]:
            out += [f'<rect class="mark" x="{x:.1f}" y="{y + 12}" width="{w:.1f}" height="28" rx="4" fill="{color}" '
                    f'data-tip="{name}, {desc}: {v:,.0f} loans ({v / total:.1%} of the test set)"/>',
                    text(x + 10, y + 31, f"{v:,.0f}", 14, "#fff", weight=600)]
        for j, (v, color, desc) in enumerate([(good, BLUE, good_txt), (bad, ORANGE, bad_txt)]):
            out += [f'<circle cx="6" cy="{y + 60 + j * 22}" r="5" fill="{color}"/>',
                    text(18, y + 65 + j * 22, f"{v / n:.0%} {desc}", 14, INK2)]
    return svg(out, "Test loans approved and rejected by the model, by outcome")


# ── 6. Does the lead survive funding costs? ─────────────────────
def chart_funding():
    x0, x1, y0, y1 = 48, W - 34, H - 46, 20
    X, Y = lambda c: x0 + 14 + c / 0.06 * (x1 - x0 - 28), lambda v: y0 - v / 600 * (y0 - y1)
    out = []
    for v in (0, 200, 400, 600):
        out += [line(x0, Y(v), x1, Y(v), AXIS if v == 0 else GRID), text(x0 - 8, Y(v) + 5, money(v), 13, INK2, "end")]
    for name, color, up in [("Approve everyone", GRAY, False), (CHOSEN, BLUE, True)]:
        vals = funding[name]
        out.append(f'<polyline points="{" ".join(f"{X(c):.1f},{Y(v):.1f}" for c, v in zip(funding["Cost_per_Dollar_Lent"], vals))}" '
                   f'fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        for c, v in zip(funding["Cost_per_Dollar_Lent"], vals):
            out.append(f'<circle class="mark" cx="{X(c):.1f}" cy="{Y(v):.1f}" r="5.5" fill="{color}" stroke="#fff" stroke-width="2" '
                       f'data-tip="{name}, funding cost {c:.0%} of the amount lent: {money(v)} per application"/>')
            if up or c < 0.03:
                out.append(text(X(c) + (10 if up else 4), Y(v) - 8 if up else Y(v) + 24, money(v), 14, weight=600, anchor="start" if up else "end") if c < 0.06
                           else text(X(c), Y(v) - 12, money(v), 14, weight=600, anchor="middle"))
    for c in funding["Cost_per_Dollar_Lent"]:
        out.append(text(X(c), y0 + 20, f"{c:.0%}", 13, INK2, "middle"))
    out.append(text((x0 + x1) / 2, H - 6, "Funding cost over the life of the loan, share of the amount lent", 13, INK2, "middle"))
    return svg(out, "Cash per application after funding costs, model against approving everyone")


def page():
    best, everyone = rules.loc[CHOSEN], rules.loc["Approve everyone"]
    losing = grades[grades["Net_per_Loan"] < 0]
    gain = average[CHOSEN] / average["Approve everyone"] - 1
    wins = (splits[CHOSEN] > splits["Approve everyone"]).sum()
    tiles = [
        ("Cash per application", money(average[CHOSEN]), f"{money(average['Approve everyone'])} if everyone is approved", "hero"),
        ("Random splits won", f"{wins} of {len(splits)}", "against approving everyone", ""),
        ("Loans approved", f"{best['Approval_Rate']:.0%}", f"{best['Default_Rate_Approved']:.1%} default, {everyone['Default_Rate_Approved']:.1%} overall", ""),
        ("Ranking power (AUC)", f"{best['Test_AUC']:.3f}", f"{rules.loc['FICO score alone', 'Test_AUC']:.3f} for FICO alone", ""),
    ]
    tiles = "".join(f'<div class="tile {c}"><span>{a}</span><b>{b}</b><small>{d}</small></div>' for a, b, d, c in tiles)
    cards = "".join([
        card("A FICO cutoff adds nothing, a model does", "Cash per application on test loans, average of 20 random splits", chart_strategies()),
        card("The cutoff is set where cash peaks", "Cash per application at each cutoff, validation loans", chart_threshold()),
        card(f"Grades {losing['grade'].iloc[0]} to {losing['grade'].iloc[-1]} lose money",
             "Average profit or loss per loan, all 80,000 loans", chart_grades()),
        card("Defaults climb faster than interest", "Share of loans that ever default, and yearly interest rate, by grade", chart_rates(),
             legend((ORANGE, "Default rate"), (BLUE, "Average interest rate"))),
        card("The model still approves some bad loans", f"Logistic Regression decisions on {everyone['Approved_Repaid'] + everyone['Approved_Defaulted']:,.0f} test loans", chart_outcomes()),
        card("The model stays ahead after funding costs", "Cash per application on test loans, cutoff chosen again at each cost", chart_funding(),
             legend((BLUE, "Logistic Regression"), (GRAY, "Approve everyone"))),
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
<h1>Choosing loans with a risk model earns {gain:.0%} more cash than approving everyone</h1>
<div class="tiles">{tiles}</div><div class="grid">{cards}</div>
<footer>Cash is what each loan really returned: all payments received minus the amount lent. A rejected application counts as $0. Every cutoff, including the FICO one, was chosen on validation loans and scored on separate test loans. The splits reuse the same 80,000 loans, so they show stability, not 20 independent tests. Funding costs are left out except in the last chart. Logistic Regression is shown as the chosen model because it is easier to explain; XGBoost earned {average['XGBoost'] / average[CHOSEN] - 1:.0%} more.</footer>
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
