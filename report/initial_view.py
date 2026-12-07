"""Render the first view as ordinary HTML so previews can display it without scripts."""
from html import escape
from math import ceil
from data_tables import HISTORY, MODELS, number


def pct(value):
    return number(value) + "%"


def rate_row(label, detail, value):
    return f'<div class="rateRow"><span>{escape(label)}<small>{escape(detail)}</small></span><b>{value}</b></div>'


def market_chart(months):
    prices = [row["ppm"] for row in months]
    low, high = min(prices), max(prices)
    coords = [(8 + 424 * i / max(1, len(prices) - 1), 85 - 70 * (p - low) / max(1, high - low))
              for i, p in enumerate(prices)]
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
    x, y = coords[-1]
    grid = "".join(f'<line x1="8" x2="432" y1="{v}" y2="{v}" stroke="#3d6458"/>' for v in (15, 50, 85))
    return (grid + f'<polygon points="8,92 {points} 432,92" fill="#88ba98" opacity=".16"/>'
            f'<polyline points="{points}" fill="none" stroke="#c0e7b1" stroke-width="2.6" stroke-linejoin="round"/>'
            f'<line x1="{x:.2f}" x2="{x:.2f}" y1="8" y2="91" stroke="#d5e7c9" stroke-dasharray="3 3" opacity=".55"/>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#e6f0d0" stroke="#103e38" stroke-width="1.4"/>')


def initial_view(data):
    test = data["comparison"]["test"]
    selected, baseline = test[data["selected"]], test["baseline"]
    bound = data["boundaryAudit"]["populations"]["test"]
    district = data["district"]["test"]["all"]
    review, station = data["review"]["all"], data["sensitivity"]["500m"]
    counts, geo, alerts = data["counts"], data["rq1"], data["rq2"]
    months = data["monthly"]
    latest = months[-1]
    month = latest["month"]
    years = sorted({row["month"][:4] for row in months})
    districts = sorted(key for key in data["district"]["test"] if key != "all")
    maximum = 5 * ceil(max(row["mape_pct"] for row in test.values()) / 5)
    bars, model_rows = [], []
    for key, label in MODELS.items():
        row = test[key]
        picked = key == data["selected"]
        width = 100 * row["mape_pct"] / maximum
        bars.append(f'<div class="barrow{" picked" if picked else ""}"><span class="name">{label}</span>'
                    f'<span class="track" aria-hidden="true"><span class="fill" style="width:{width:.6f}%"></span></span>'
                    f'<strong>{pct(row["mape_pct"])}</strong></div>')
        values = [label, pct(row["mape_pct"]), pct(row["hit10_pct"]), pct(row["over10_pct"]), number(row["mae_eok"]) + "억원"]
        cells = "".join(f"<td>{value}</td>" for value in values)
        model_rows.append(f'<tr class="{"picked" if picked else ""}">{cells}</tr>')

    history = []
    for key, label in HISTORY.items():
        row = data["history"]["test"].get(key)
        if row:
            history.append(rate_row(label, f'{row["n"]:,}건', pct(row["mape_pct"])))
    cancel = []
    for name, population, cancelled in (("관찰기간을 채운 전체 거래", alerts["n"], alerts["cancelled"]),
                                       ("고가 잔차 상위 5%", alerts["top_n"], alerts["top_c"])):
        cancel.append(rate_row(name, f"{population:,}건 중 {cancelled:,}건 해제", pct(100 * cancelled / population)))

    return {
        "excess-intro": f'{bound["selected_model_over_n"] - bound["baseline_fraction_over_n"]:,}건 늘었습니다.',
        "hero-mape": pct(selected["mape_pct"]), "hero-hit": pct(selected["hit10_pct"]),
        "hero-over": pct(selected["over10_pct"]), "hero-baseline": pct(baseline["mape_pct"]),
        "hero-overbase": pct(baseline["over10_pct"]),
        "year-options": "".join(f'<option value="{escape(year)}">{escape(year)}년</option>' for year in years),
        "district-options": '<option value="all">서울 전체</option>' + "".join(
            f'<option value="{escape(name)}">{escape(name)}</option>' for name in districts),
        "market-plot": market_chart(months), "market-value": f'{latest["ppm"]:,.0f}',
        "market-from": months[0]["month"].replace("-", "."), "market-to": month.replace("-", "."),
        "market-caption": f'{month[:4]}년 {int(month[5:])}월 · 분석 거래 {latest["n"]:,}건',
        "model-sample": f'{selected["n"]:,}', "model-bars": "".join(bars), "model-table": "".join(model_rows),
        "boost-basic": pct(test["boost_basic"]["mape_pct"]), "boost-expanded": pct(test["boost_expanded"]["mape_pct"]),
        "quarters": str(sum(delta > 0 for delta in data["rq3"].values())),
        "district-sample": f'미해제 거래 {district["n"]:,}건', "district-mape": pct(district["mape_pct"]),
        "district-hit": pct(district["hit10_pct"]), "district-coverage": pct(district["coverage_pct"]),
        "district-width": pct(district["median_width_pct"]), "history-list": "".join(history),
        "cancel-rates": "".join(cancel), "cancel-share": pct(100 * alerts["top_c"] / alerts["cancelled"]),
        "cancel-gap": f'{abs(alerts["cancel_comparison"]["diff"]):,.2f}',
        "direct-gap": f'{abs(alerts["direct_comparison"]["diff"]):,.2f}',
        "review-scarce": f'{review["no_history"]:,} / {review["n"]:,}건',
        "review-out": f'{review["above_interval"]:,} / {review["n"]:,}건',
        "review-actual": number(review["median_actual"]) + "억원", "review-pred": number(review["median_prediction"]) + "억원",
        "review-residual": pct(review["median_residual"]),
        "geo-estimate": "+" + pct(station["pct"]), "geo-lo": "+" + pct(station["lo"]), "geo-hi": "+" + pct(station["hi"]),
        "geo-n": f'{station["n"]:,}건', "eligible": f'{geo["eligible"]:,}', "matched": f'{geo["matched"]:,}',
        "gu": str(counts["gu"]), "raw": f'{counts["raw"]:,}', "uncancelled": f'{counts["uncancelled"]:,}',
        "exact-ties": str(bound["exact_upper_ties"]), "baseline-count": f'{bound["baseline_fraction_over_n"]:,}',
        "original-count": f'{bound["baseline_original_float_over_n"]:,}', "rounded-count": f'{bound["baseline_exported_unit_over_n"]:,}',
    }
