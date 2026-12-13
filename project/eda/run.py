"""탐색적 데이터 분석(EDA)과 시각화.

실행: python project/eda/run.py   (저장소 루트에서, 약 30초)
입력: trades/trades.csv.gz, geo/trade_geo.csv.gz, macro/lagged.csv
출력: eda/results/ 아래 그림(fig*.png), 표(*.csv), 요약(eda_summary.json)
표본 정의는 inference.py의 trades()·in_scope()와 같다.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from inference import in_scope, trades  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

# 색: 고려대 크림슨(PANTONE 202C, #8B0029)을 강조색으로, 나머지는 따뜻한 회색
CRIMSON, BLUE, GRAY, LIGHT, INK, MUTED = "#8B0029", "#2F6690", "#A89C99", "#DAD3D1", "#231F20", "#6F6667"
for name in ["Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "axes.unicode_minus": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ECE8E7", "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
SUMMARY = {}


SOURCES = {}


def save(fig, name, source):
    # 출처는 보고서 그림 설명에 쓰도록 sources.json에 모은다(그림 안 글자와 겹치지 않게)
    SOURCES[name] = source
    fig.savefig(OUT / name)
    plt.close(fig)


def csv(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def won(v):
    return f"{v/10000:.1f}억" if v >= 10000 else f"{v:,.0f}만"


# ---------------------------------------------------------------- 데이터
raw = trades()
geo = pd.read_csv(ROOT / "geo/trade_geo.csv.gz", low_memory=False)
assert len(geo) == len(raw) and (geo.row_id.values == raw.row_id.values).all()
raw = raw.join(geo[["distance_m", "households", "match_method"]])
raw["age"] = raw.date.dt.year - raw.year
raw["ym"] = raw.date.dt.to_period("M")
scope = in_scope(raw)
base = raw.loc[scope & raw.cancelled.isna()].copy()
base["log_ppm"] = np.log(base.ppm)
SRC = "서울부동산정보광장 아파트 매매 실거래(2020.1~2026.9, 2026.12.7 수집)"

# ---------------------------------------------------------------- 1. 정제 흐름
steps = [("원자료(계약일 2020.1~2026.9)", len(raw))]
m = pd.Series(True, index=raw.index)
for label, cond in [("전용 20㎡ 미만 제외", raw.area.ge(20)), ("거래금액 5천만 원 미만 제외", raw.amount.ge(5000)),
                    ("해제 신고 거래 제외", raw.cancelled.isna())]:
    m &= cond
    steps.append((label, int(m.sum())))
flow = pd.DataFrame(steps, columns=["단계", "남은 건수"])
flow["제외 건수"] = (-flow["남은 건수"].diff()).fillna(0).astype(int)
csv(flow, "01_cleaning_flow.csv")
fig, ax = plt.subplots(figsize=(7.2, 2.6))
y = np.arange(len(flow))[::-1]
ax.barh(y, flow["남은 건수"], color=[GRAY] * (len(flow) - 1) + [CRIMSON], height=0.55)
for yi, (_, r) in zip(y, flow.iterrows()):
    tail = f"  (−{r['제외 건수']:,})" if r["제외 건수"] else ""
    ax.text(r["남은 건수"] + 4000, yi, f"{r['남은 건수']:,}건{tail}", va="center", fontsize=9, color=INK)
ax.set_yticks(y, flow["단계"])
ax.set_xlim(0, 470000)
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v/10000:.0f}만"))
ax.set_title("데이터 정제 단계별 남은 거래 수")
ax.grid(axis="y", visible=False)
save(fig, "fig01_cleaning_flow.png", SRC)
SUMMARY["cleaning"] = flow.to_dict("records")

# ---------------------------------------------------------------- 2. 월별 거래량
monthly = base.groupby("ym").agg(n=("amount", "size"), med_ppm=("ppm", "median"),
                                 med_amount=("amount", "median")).reset_index()
rate = pd.read_csv(ROOT / "macro/lagged.csv")
rate["ym"] = pd.PeriodIndex(rate.month, freq="M")
monthly = monthly.merge(rate[["ym", "policy_rate_lag1"]], on="ym", how="left")
monthly["month"] = monthly.ym.astype(str)
csv(monthly.drop(columns="ym"), "02_monthly.csv")
x = monthly.ym.dt.to_timestamp()
fig, ax = plt.subplots(figsize=(7.2, 2.8))
low = monthly.n.idxmin()
ax.bar(x, monthly.n, width=24, color=[CRIMSON if i == low else GRAY for i in monthly.index])
ax.annotate(f"최저 {monthly.n[low]:,}건\n({monthly.month[low]})", (x[low], monthly.n[low]),
            xytext=(0, 28), textcoords="offset points", ha="center", fontsize=8.5, color=CRIMSON,
            arrowprops=dict(arrowstyle="-", color=CRIMSON, lw=0.8))
hi = monthly.n.idxmax()
ax.annotate(f"최고 {monthly.n[hi]:,}건 ({monthly.month[hi]})", (x[hi], monthly.n[hi]), xytext=(6, -2),
            textcoords="offset points", fontsize=8.5, color=INK)
ax.set_title("월별 거래 건수(해제 제외)")
ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
save(fig, "fig02_monthly_volume.png", SRC)

# 3. 가격 추이와 금리: 축을 공유하지 않는 위아래 두 패널(이중 축 사용 안 함)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
a1.plot(x, monthly.med_ppm, color=CRIMSON, lw=2)
for when in ["2021-10", "2023-01", "2026-09"]:
    i = monthly.index[monthly.month == when][0]
    a1.plot(x[i], monthly.med_ppm[i], "o", ms=5, color=CRIMSON)
    a1.annotate(f"{monthly.med_ppm[i]:,.0f}만 원\n({when})", (x[i], monthly.med_ppm[i]), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=8.5, color=INK)
a1.set_ylim(monthly.med_ppm.min() * 0.85, monthly.med_ppm.max() * 1.15)
a1.set_title("월별 ㎡당 중위가격(위)과 한국은행 기준금리(아래)")
a1.set_ylabel("㎡당 중위가격(만 원)")
a2.step(x, monthly.policy_rate_lag1, where="post", color=BLUE, lw=2)
a2.set_ylabel("기준금리(%, 1개월 시차)")
a2.set_ylim(0, 4.2)
save(fig, "fig03_price_and_rate.png", SRC + " · 한국은행 기준금리")
r_s = stats.spearmanr(monthly.policy_rate_lag1, monthly.n, nan_policy="omit")
SUMMARY["monthly"] = dict(
    min_month=monthly.month[low], min_n=int(monthly.n[low]), max_month=monthly.month[hi], max_n=int(monthly.n[hi]),
    ppm_2021_10=float(monthly.loc[monthly.month == "2021-10", "med_ppm"].iloc[0]),
    ppm_2023_01=float(monthly.loc[monthly.month == "2023-01", "med_ppm"].iloc[0]),
    ppm_2026_09=float(monthly.loc[monthly.month == "2026-09", "med_ppm"].iloc[0]),
    spearman_rate_volume=float(r_s.statistic), spearman_rate_volume_p=float(r_s.pvalue))
yearly = base.groupby(base.date.dt.year).agg(n=("amount", "size"), med_ppm=("ppm", "median"),
                                              med_amount=("amount", "median")).reset_index(names="year")
csv(yearly, "03_yearly.csv")

# ---------------------------------------------------------------- 4. 가격 분포
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
a1.hist(base.amount / 10000, bins=np.arange(0, 60.5, 1), color=GRAY, edgecolor="white", linewidth=0.4)
a1.axvline(base.amount.median() / 10000, color=CRIMSON, lw=1.5)
a1.text(base.amount.median() / 10000 + 1, a1.get_ylim()[1] * 0.85, f"중위 {won(base.amount.median())} 원",
        color=CRIMSON, fontsize=8.5)
a1.set_title("거래금액 분포")
a1.set_xlabel("거래금액(억 원, 60억 이하 표시)")
a2.hist(base.log_ppm, bins=60, color=GRAY, edgecolor="white", linewidth=0.4)
a2.set_title("로그 ㎡당 가격 분포")
a2.set_xlabel("ln(㎡당 가격, 만 원)")
for a in (a1, a2):
    a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v/1000:.0f}천"))
save(fig, "fig04_price_distribution.png", SRC)
dist = dict(n=len(base), amount_median=float(base.amount.median()), amount_mean=float(base.amount.mean()),
            amount_p99=float(base.amount.quantile(.99)), amount_max=float(base.amount.max()),
            amount_skew=float(stats.skew(base.amount)), ppm_skew=float(stats.skew(base.ppm)),
            log_ppm_skew=float(stats.skew(base.log_ppm)), ppm_median=float(base.ppm.median()),
            share_over_60eok=float(base.amount.gt(600000).mean()))
SUMMARY["distribution"] = dist

# ---------------------------------------------------------------- 5. 자치구별 가격
gu = base.groupby("gu").ppm.describe(percentiles=[.1, .25, .5, .75, .9])
gu = gu.sort_values("50%").reset_index()
csv(gu, "05_district_ppm.csv")
fig, ax = plt.subplots(figsize=(7.2, 5.6))
order = gu.gu.tolist()
data = [base.loc[base.gu == g, "ppm"].values for g in order]
bp = ax.boxplot(data, orientation="horizontal", whis=(10, 90), showfliers=False, widths=0.6, patch_artist=True,
                medianprops=dict(color=INK, lw=1.4))
top3 = set(order[-3:])
for patch, g in zip(bp["boxes"], order):
    patch.set(facecolor=CRIMSON if g in top3 else LIGHT, edgecolor=MUTED, linewidth=0.6)
ax.set_yticks(range(1, len(order) + 1), order, fontsize=8.5)
ax.set_xlabel("㎡당 가격(만 원) · 상자 25~75%, 수염 10~90%")
ax.set_title("자치구별 ㎡당 가격 분포(중위값 순)")
ax.grid(axis="y", visible=False)
save(fig, "fig05_district_ppm.png", SRC)
SUMMARY["district"] = dict(top=gu.tail(3)[["gu", "50%"]].to_dict("records"), bottom=gu.head(3)[["gu", "50%"]].to_dict("records"),
                           ratio_top_bottom=float(gu["50%"].iloc[-1] / gu["50%"].iloc[0]),
                           kruskal_H=float(stats.kruskal(*data).statistic))

# ---------------------------------------------------------------- 6. 주택 특성과 가격
def binned(col, bins, labels):
    c = pd.cut(base[col], bins=bins, labels=labels, right=False)
    t = base.groupby(c, observed=True).ppm.agg(["size", "median"]).reset_index()
    t.columns = ["구간", "건수", "㎡당 중위가격"]
    return t

area_t = binned("area", [20, 40, 60, 85, 102, 135, 400], ["20~40", "40~60", "60~85", "85~102", "102~135", "135+"])
age_t = binned("age", [-5, 5, 10, 20, 30, 40, 80], ["5년 미만", "5~10", "10~20", "20~30", "30~40", "40+"])
floor_t = binned("floor", [-5, 1, 6, 11, 16, 21, 100], ["지하·0", "1~5", "6~10", "11~15", "16~20", "21+"])
for name, t in [("area", area_t), ("age", age_t), ("floor", floor_t)]:
    csv(t, f"06_ppm_by_{name}.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for a, (title, t, xl) in zip(axes, [("전용면적(㎡)", area_t, "면적"), ("연식(년)", age_t, "연식"), ("층", floor_t, "층")]):
    t = t[t["건수"] >= 200]
    hi_i = t["㎡당 중위가격"].idxmax()
    a.bar(range(len(t)), t["㎡당 중위가격"], color=[CRIMSON if i == hi_i else GRAY for i in t.index], width=0.7)
    a.set_xticks(range(len(t)), t["구간"], rotation=40, fontsize=7.5)
    a.set_title(title, fontsize=9.5)
    a.grid(axis="x", visible=False)
axes[0].set_ylabel("㎡당 중위가격(만 원)")
fig.suptitle("면적·연식·층 구간별 ㎡당 중위가격", x=0.0, ha="left", fontsize=11, fontweight="bold", y=1.04)
save(fig, "fig06_ppm_by_features.png", SRC + " · 건수 200건 미만 구간 제외")
rho = {c: float(stats.spearmanr(base[c], base.ppm, nan_policy="omit").statistic) for c in ["area", "age", "floor"]}
SUMMARY["features"] = dict(spearman_with_ppm=rho, age_ppm=age_t.to_dict("records"))

# ---------------------------------------------------------------- 7. 역 거리와 좌표 결합률
mg = base.dropna(subset=["distance_m"])
bands = pd.cut(mg.distance_m, [0, 250, 500, 750, 1000, 1500, 10000],
               labels=["250m 이내", "250~500m", "500~750m", "750m~1km", "1~1.5km", "1.5km 초과"], right=False)
dist_t = mg.groupby(bands, observed=True).ppm.agg(["size", "median"]).reset_index()
dist_t.columns = ["거리 구간", "건수", "㎡당 중위가격"]
csv(dist_t, "07_ppm_by_station_distance.csv")
cov = base.assign(m=base.distance_m.notna()).groupby("gu").m.mean().sort_values().reset_index(name="결합률")
csv(cov, "07_geo_match_by_district.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 4.6), gridspec_kw=dict(width_ratios=[1, 1.1]))
a1.bar(range(len(dist_t)), dist_t["㎡당 중위가격"], color=[CRIMSON] * 2 + [GRAY] * 4, width=0.7)
for i, r in dist_t.iterrows():
    a1.text(i, r["㎡당 중위가격"] + 25, f"{r['㎡당 중위가격']:,.0f}", ha="center", fontsize=7.5, color=INK)
a1.set_xticks(range(len(dist_t)), dist_t["거리 구간"], rotation=40, fontsize=7.5)
a1.set_title("역까지 거리별 ㎡당 중위가격", fontsize=10)
a1.set_ylabel("만 원(통제 전 단순 비교)")
a1.grid(axis="x", visible=False)
a2.barh(range(len(cov)), cov["결합률"] * 100, color=[CRIMSON if v < .3 else GRAY for v in cov["결합률"]], height=0.65)
a2.set_yticks(range(len(cov)), cov.gu, fontsize=8)
a2.axvline(mg.shape[0] / len(base) * 100, color=INK, lw=0.8, ls="--")
a2.set_title("자치구별 단지 좌표 결합률(%)", fontsize=10)
a2.grid(axis="y", visible=False)
a2.set_xlim(0, 100)
save(fig, "fig07_station_distance.png", SRC + " · 서울시 공동주택 단지·지하철역 좌표 결합")
SUMMARY["geo"] = dict(matched=int(len(mg)), matched_share=float(len(mg) / len(base)),
                      within_500=float(mg.distance_m.lt(500).mean()), lowest=cov.head(3).to_dict("records"),
                      highest=cov.tail(3).to_dict("records"), median_distance=float(mg.distance_m.median()))

# ---------------------------------------------------------------- 8. 거래유형 구성
sc = raw.loc[scope].copy()
sc["유형"] = sc.deal_type.fillna("미상")
ty = pd.crosstab(sc.date.dt.year, sc["유형"], normalize="index").mul(100)
ty = ty[[c for c in ["중개거래", "직거래", "미상"] if c in ty]]
csv(ty.reset_index(names="연도").round(2), "08_deal_type_by_year.csv")
fig, ax = plt.subplots(figsize=(7.2, 2.8))
left = np.zeros(len(ty))
cols = {"중개거래": BLUE, "직거래": CRIMSON, "미상": LIGHT}
for c in ty.columns:
    ax.barh(ty.index.astype(str), ty[c], left=left, color=cols[c], label=c, height=0.62, edgecolor="white", linewidth=1)
    for yi, (v, l) in enumerate(zip(ty[c], left)):
        if v >= 4:
            ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white" if c != "미상" else INK)
    left += ty[c].values
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
ax.set_title("연도별 거래유형 구성(%) · 거래유형 신고는 2021년 11월부터", pad=22)
ax.grid(axis="y", visible=False)
save(fig, "fig08_deal_type_by_year.png", SRC)

# 9. 60일 내 해제율(계약 월별)
sc["cancel_date"] = pd.to_datetime(sc.cancelled, errors="coerce", format="mixed")
sc["c60"] = (sc.cancel_date - sc.date).dt.days.le(60) & sc.cancel_date.notna()
cm = sc.groupby("ym").agg(n=("c60", "size"), cancel60=("c60", "mean")).reset_index()
cm["cancel60"] *= 100
cm["month"] = cm.ym.astype(str)
csv(cm.drop(columns="ym"), "09_cancel60_by_month.csv")
fig, ax = plt.subplots(figsize=(7.2, 2.6))
xc = cm.ym.dt.to_timestamp()
ax.plot(xc, cm.cancel60, color=CRIMSON, lw=1.8)
pk = cm.cancel60.idxmax()
ax.annotate(f"{cm.cancel60[pk]:.1f}% ({cm.month[pk]})", (xc[pk], cm.cancel60[pk]), xytext=(8, 0),
            textcoords="offset points", fontsize=8.5, color=CRIMSON, va="center")
ax.set_ylim(0, cm.cancel60.max() * 1.25)
ax.set_title("계약 월별 60일 이내 해제 비율(%)")
save(fig, "fig09_cancel_rate.png", SRC + " · 해제일 − 계약일 ≤ 60일")
dt = sc.loc[sc.date.ge("2021-11-01")]
SUMMARY["deal_type"] = dict(
    share_2025=ty.loc[2025].round(2).to_dict(), share_2026=ty.loc[2026].round(2).to_dict(),
    cancel60_overall=float(sc.c60.mean() * 100), cancel60_peak_month=cm.month[pk], cancel60_peak=float(cm.cancel60[pk]),
    cancel_any=int(sc.cancel_date.notna().sum()),
    cancel60_by_type_since_2021_11=(dt.groupby("유형").c60.mean() * 100).round(2).to_dict(),
    median_ppm_by_type_since_2021_11=dt.loc[dt.cancel_date.isna()].groupby("유형").ppm.median().round(0).to_dict())

# ---------------------------------------------------------------- 10. 비교 거래 가능성
# 같은 단지(구·동·단지명·지번)에서 면적 차이 5㎡ 이내 거래가 평가 시점 31~213일 전(= 신고 지연 31일을 둔 6개월 창)에 있었는가
b = base.sort_values("date").copy()
b["cx"] = b.gu + "|" + b.dong.astype(str) + "|" + b.name.astype(str) + "|" + b.lot.astype(str)
b["d"] = (b.date - pd.Timestamp("2020-01-01")).dt.days.values
has = np.zeros(len(b), dtype=bool)
pos = {k: i for i, k in enumerate(b.index)}
for _, g in b.groupby("cx", sort=False):
    if len(g) < 2:
        continue
    d, a, idx = g.d.values, g.area.values, g.index.values
    for j in range(len(g)):
        w = (d >= d[j] - 213) & (d <= d[j] - 31) & (np.abs(a - a[j]) <= 5)
        if w.any():
            has[pos[idx[j]]] = True
b["comparable"] = has
comp_y = b.loc[b.date.ge("2020-08-01")].groupby(b.date.dt.year).comparable.mean().mul(100).reset_index()
comp_y.columns = ["연도", "비교 거래 있음(%)"]
csv(comp_y, "10_comparable_by_year.csv")
per_cx = b.groupby("cx").size()
size_bins = pd.cut(per_cx, [0, 1, 5, 20, 100, 100000], labels=["1건", "2~5건", "6~20건", "21~100건", "101건+"])
cx_t = pd.DataFrame({"단지 수": per_cx.groupby(size_bins, observed=False).size(),
                     "거래 수": per_cx.groupby(size_bins, observed=False).sum()}).reset_index(names="단지당 거래")
cx_t["거래 비중(%)"] = cx_t["거래 수"] / cx_t["거래 수"].sum() * 100
csv(cx_t, "10_trades_per_complex.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
a1.bar(comp_y["연도"].astype(str), comp_y["비교 거래 있음(%)"], color=[CRIMSON if y_ == 2022 else GRAY for y_ in comp_y["연도"]], width=0.65)
for i, v in enumerate(comp_y["비교 거래 있음(%)"]):
    a1.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
a1.set_ylim(0, 100)
a1.set_title("비교 거래가 있는 거래 비율(%)", fontsize=10)
a1.grid(axis="x", visible=False)
a2.bar(range(len(cx_t)), cx_t["단지 수"], color=GRAY, width=0.65)
a2.set_xticks(range(len(cx_t)), ["1", "2~5", "6~20", "21~100", "101+"], fontsize=8.5)
a2.set_xlabel("단지당 거래 건수")
for i, r in cx_t.iterrows():
    a2.text(i, r["단지 수"] + 30, f"{r['단지 수']:,}개\n거래 {r['거래 비중(%)']:.1f}%" if r['거래 비중(%)'] < 1 else f"{r['단지 수']:,}개\n거래 {r['거래 비중(%)']:.0f}%", ha="center", fontsize=7.2, color=INK)
a2.set_ylim(0, cx_t["단지 수"].max() * 1.35)
a2.set_title("단지당 거래 건수별 단지 수", fontsize=10)
a2.grid(axis="x", visible=False)
save(fig, "fig10_comparable_sales.png", SRC + " · 2020.8 이후, 같은 단지·면적 ±5㎡·31~213일 전 거래")
SUMMARY["comparable"] = dict(by_year=comp_y.to_dict("records"), overall_since_2020_08=float(b.loc[b.date.ge("2020-08-01"), "comparable"].mean() * 100),
                             complexes=int(len(per_cx)), single_trade_complexes=int((per_cx == 1).sum()),
                             table=cx_t.to_dict("records"))

# ---------------------------------------------------------------- 11. 변수 간 상관
cv = mg[["log_ppm", "area", "age", "floor", "distance_m", "households"]].dropna()
names = {"log_ppm": "ln ㎡당가격", "area": "전용면적", "age": "연식", "floor": "층", "distance_m": "역 거리", "households": "세대수"}
corr = cv.corr(method="spearman").rename(index=names, columns=names)
corr.reset_index(names="변수").round(3).pipe(csv, "11_spearman_corr.csv")
fig, ax = plt.subplots(figsize=(5.4, 4.4))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("kd", [BLUE, "#F2F0EF", CRIMSON])
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right", fontsize=8.5)
ax.set_yticks(range(len(corr)), corr.index, fontsize=8.5)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > .55 else INK)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="스피어만 상관계수")
ax.set_title("주요 변수 간 스피어만 상관")
save(fig, "fig11_correlation.png", SRC + f" · 좌표 결합 거래 {len(cv):,}건")
SUMMARY["correlation"] = dict(n=int(len(cv)), with_log_ppm=corr["ln ㎡당가격"].drop("ln ㎡당가격").round(3).to_dict())

(OUT / "sources.json").write_text(json.dumps(SOURCES, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "eda_summary.json").write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps(SUMMARY, ensure_ascii=False, indent=1, default=str)[:6000])
