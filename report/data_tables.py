"""Render the report's aggregate tables for browsers and text-only previews."""

from decimal import Decimal, ROUND_HALF_UP
from html import escape


PERIODS = {
    "test": "2026년 1~9월 최종 평가",
    "validation": "2025년 1~12월 수집일 기준",
    "selection": "2025년 1~12월 모델 선정 당시",
}
MODELS = {
    "baseline": "6개월 거래 평균",
    "hedonic": "헤도닉 선형회귀",
    "rf": "랜덤포레스트",
    "boost_basic": "부스팅 · 기본",
    "boost_expanded": "부스팅 · 확장",
}
HISTORY = {
    "complex_area": "동일 단지·면적대",
    "dong": "법정동 평균으로 대체",
    "gu": "자치구 평균으로 대체",
    "seoul": "서울 평균으로 대체",
}
RADII = {
    "500m": "500m 이내",
    "450m": "450m 이내",
    "550m": "550m 이내",
    "500m_exclude_450_to_550": "500m 기준 · 450~550m 제외",
}


def number(value):
    """Match the two-decimal rounding of the Korean browser display."""
    rounded = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{rounded:,.2f}"


def table(title, caption, headers, rows):
    def cell(value):
        return escape(str(value))

    heading = "".join(f'<th scope="col">{cell(label)}</th>' for label in headers)
    body = []
    for name, *values in rows:
        fields = "".join(f"<td>{cell(value)}</td>" for value in values)
        body.append(f'<tr><th scope="row">{cell(name)}</th>{fields}</tr>')
    return (
        f'<details class="appendix"><summary>{cell(title)}</summary>'
        f'<div class="tableWrap" role="region" aria-label="{cell(title)}" tabindex="0">'
        f'<table><caption>{cell(caption)}</caption><thead><tr>{heading}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div></details>'
    )


def render_data_tables(data):
    """Return all selectable aggregates as native HTML tables."""
    tables = []
    months = data["monthly"]
    market_period = f'{months[0]["month"]}~{months[-1]["month"]}'
    tables.append(table(
        "월별 실거래 단가",
        f"{market_period} 서울 아파트 거래의 전용면적 ㎡당 가격 중앙값. 해제된 거래는 제외했다.",
        ["계약월", "거래 수(건)", "중위가격(만원/㎡)"],
        [(row["month"], f'{row["n"]:,}', number(row["ppm"])) for row in months],
    ))

    metrics = ["mape_pct", "hit10_pct", "over10_pct", "mae_eok"]
    metric_labels = ["평균 오차율(%)", "±10% 적중률(%)", "10% 초과 과대예측률(%)",
                     "평균 절대오차(억원)"]
    tables.append(table(
        "모델별 예측 성능",
        "각 평가 시점에서 같은 거래 표본으로 다섯 모델을 비교했다.",
        ["모델", "평가 시점", "거래 수(건)", *metric_labels],
        [(MODELS[model], PERIODS[period], f'{row["n"]:,}', *[number(row[k]) for k in metrics])
         for period, models in data["comparison"].items()
         for model, row in models.items()],
    ))

    selected = MODELS[data["selected"]]
    tables.append(table(
        "서울 전체와 자치구별 예측 성능",
        f"해제되지 않은 거래로 {selected}를 평가했다. 서울 전체 행은 같은 기간 25개 구의 거래를 함께 집계한 결과다.",
        ["지역", "평가 시점", "거래 수(건)", *metric_labels, "90% 예측구간 포함률(%)",
         "예측가 대비 구간폭 중앙값(%)"],
        [("서울 전체" if name == "all" else name, PERIODS[period], f'{row["n"]:,}',
          *[number(row[k]) for k in (*metrics, "coverage_pct", "median_width_pct")])
         for period, districts in data["district"].items() for name, row in districts.items()],
    ))
    tables.append(table(
        "비교 거래를 찾은 범위별 예측 성능",
        f"최근 6개월 동안 같은 단지에서 비교 거래를 찾았을 때와 더 넓은 지역의 평균을 썼을 때의 {selected} 성능이다.",
        ["비교 거래 범위", "평가 시점", "거래 수(건)", *metric_labels],
        [(HISTORY[level], PERIODS[period], f'{row["n"]:,}', *[number(row[k]) for k in metrics])
         for period, levels in data["history"].items() for level, row in levels.items()],
    ))

    r = data["rq2"]
    cancel_groups = [
        ("계약 후 60일이 지난 전체 거래", r["n"], r["cancelled"]),
        ("잔차율 상위 5%", r["top_n"], r["top_c"]),
    ]
    tables.append(table(
        "잔차율 상위 5%와 전체 거래의 계약 해제율",
        "2026년 1~9월 계약 후 60일이 지난 거래를 집계했다. 각 집단의 해제 건수를 해당 집단의 거래 수로 나눴다.",
        ["집단", "거래 수(건)", "60일 내 해제(건)", "60일 내 해제율(%)"],
        [(name, f"{count:,}", f"{cancelled:,}", number(100 * cancelled / count))
         for name, count, cancelled in cancel_groups],
    ))

    rows = []
    start = 1
    for key in ["all", *sorted((key for key in data["review"] if key != "all"), key=int)]:
        group = data["review"][key]
        count = group["n"]
        if key == "all":
            rank = f"상위 {count}건 전체"
        else:
            rank = f"{start}~{start + count - 1}위"
            start += count
        rows.append((rank, f"{count:,}", f'{group["no_history"]:,}',
                     f'{group["above_interval"]:,}', number(group["median_actual"]),
                     number(group["median_prediction"]), number(group["median_residual"])))
    tables.append(table(
        "잔차율 상위 50건의 가격과 비교 거래",
        "2026년 1~9월 계약 후 60일이 지난 거래를 대상으로 실거래가가 예측가를 웃돈 비율이 큰 순서로 집계했다.",
        ["잔차율 순위", "거래 수(건)", "비교 거래 없음(건)", "예측구간 상단 초과(건)",
         "실거래가 중앙값(억원)", "예측가 중앙값(억원)", "잔차율 중앙값(%)"],
        rows,
    ))

    tables.append(table(
        "역과의 거리 기준별 가격 차이",
        f"{market_period} 거래의 조정 가격 차이. 신뢰구간은 같은 단지에서 반복된 거래를 반영했다.",
        ["역세권 경계", "분석 거래(건)", "조정 가격 차이(%)", "95% 신뢰구간 하한(%)",
         "95% 신뢰구간 상한(%)"],
        [(RADII[key], f'{row["n"]:,}', number(row["pct"]), number(row["lo"]), number(row["hi"]))
         for key, row in data["sensitivity"].items()],
    ))
    return (
        '<details class="appendix data-tables" id="data-tables">'
        '<summary>전체 데이터 표</summary>' + "\n".join(tables) + "</details>"
    )
