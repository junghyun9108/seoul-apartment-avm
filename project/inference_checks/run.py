"""RQ1 assumption checks, district heterogeneity and RQ2 decision table.

Extends `project/inference.py` (RQ1, RQ2) without changing its estimates:
- RQ1: variance and shape checks behind the Welch test, the Welch mean difference
  with a 95% CI, station-distance bands, district-by-district premiums and
  their heterogeneity, and money conversion of the controlled premium.
- RQ2: the pre-registered decision rule of the project plan (alpha 0.025 after
  Bonferroni, |r| >= 0.1, median gap >= 2%p in the hypothesised direction),
  the residual-rate shape of each group, quarterly consistency and the
  cancellation rate along the residual-rate ladder.

Run from the repository root: python project/inference_checks/run.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inference import SNAPSHOT, in_scope, regress_cluster, trades

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

OUT = HERE / "results"
ALPHA_RQ2 = 0.05 / 2          # two comparisons, Bonferroni (plan section 2.3)
MIN_R, MIN_GAP_PP = 0.1, 2.0  # effect size and practical gap of the plan
BANDS = ["250m 이내", "250~500m", "500~750m", "750m~1km", "1~1.5km", "1.5km 초과"]
MIN_GROUP = 300               # near and far trades required for a district estimate
INK, ACCENT, MUTED = "#294859", "#a74826", "#9aa7ae"


def save_json(name, obj):
    def as_python(v):
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, default=as_python,
                                       allow_nan=False, indent=2), encoding="utf-8")


def save_csv(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def set_font():
    if Path("C:/Windows/Fonts/malgun.ttf").exists():
        plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]  # DejaVu supplies U+2212 missing from Malgun
    else:
        fonts = {x.name for x in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next((v for v in ("Noto Sans CJK KR", "AppleGothic", "NanumGothic")
                                            if v in fonts), "sans-serif")
    plt.rcParams["axes.unicode_minus"] = False


def tidy(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.grid(axis="y", alpha=.13)


# ───────────────────────────── RQ1 ─────────────────────────────
def rq1_sample():
    """Same eligible rows as inference.rq1 (in scope, uncancelled, located, controls known)."""
    source = trades()
    geo = pd.read_csv(HERE.parent / "geo/trade_geo.csv.gz",
                      usecols=["row_id", "distance_m", "complex_key"], low_memory=False)
    if not np.array_equal(source.row_id, geo.row_id):
        raise ValueError("Row IDs are out of order")
    data = source.loc[in_scope(source) & source.cancelled.isna()].merge(
        geo, on="row_id", how="left", validate="one_to_one")
    ok = data.distance_m.notna() & data.year.between(1850, data.date.dt.year) & data.floor.notna()
    d = data.loc[ok].copy()
    fallback = d.gu.astype(str) + "|" + d.dong.astype(str) + "|" + d.lot.astype(str) + "|" + d.name.astype(str)
    d["cluster_key"] = d.complex_key.fillna(fallback)
    d["near"] = d.distance_m.le(500)
    d["log_ppm"] = np.log(d.ppm)
    return d


def regress_bands(d, bands, groups):
    """Cluster-robust OLS with several distance-band dummies (reference: beyond 1.5 km)."""
    controls = pd.DataFrame({"constant": 1., "area": d.area, "age": d.date.dt.year - d.year, "floor": d.floor})
    labels = [c for c in BANDS if c != "1.5km 초과"]
    exposure = pd.get_dummies(bands).reindex(columns=labels, fill_value=False).astype(float)
    dummies = pd.get_dummies(pd.DataFrame({"gu": d.gu.astype(str),
                             "quarter": d.date.dt.to_period("Q").astype(str)}), drop_first=True)
    X = pd.concat([exposure, controls, dummies], axis=1).to_numpy(dtype="float64")
    y = d.log_ppm.to_numpy()
    inv = np.linalg.pinv(X.T @ X)
    beta = inv @ (X.T @ y)
    error = y - X @ beta
    ids = pd.factorize(groups)[0]
    g, n, k = ids.max() + 1, *X.shape
    m = exposure.shape[1]
    infl = (X @ inv[:, :m]) * error[:, None]
    scores = np.vstack([np.bincount(ids, weights=infl[:, j], minlength=g) for j in range(m)]).T
    cov = scores.T @ scores * (g / (g - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(cov))
    crit = stats.t.ppf(.975, g - 1)
    rows = []
    for j, name in enumerate(exposure.columns):
        b = beta[j]
        rows.append(dict(band=name, n=int(exposure.iloc[:, j].sum()), log_coef=b, pct=100 * math.expm1(b),
                         lo=100 * math.expm1(b - crit * se[j]), hi=100 * math.expm1(b + crit * se[j]),
                         p=float(2 * stats.t.sf(abs(b / se[j]), g - 1))))
    return pd.DataFrame(rows)


def rq1():
    d = rq1_sample()
    a, b = d.loc[d.near, "log_ppm"], d.loc[~d.near, "log_ppm"]

    # 1) Assumptions behind the Welch t-test
    levene = stats.levene(a, b, center="median")            # Brown-Forsythe variant
    shape = {name: dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                        skew=float(stats.skew(v)), excess_kurtosis=float(stats.kurtosis(v)))
             for name, v in (("near", a), ("far", b))}
    # 2) Welch difference of mean log price with the Welch-Satterthwaite CI
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff, se = a.mean() - b.mean(), math.sqrt(va + vb)
    df_w = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    crit = stats.t.ppf(.975, df_w)
    welch = dict(log_diff=diff, df=df_w, pct=100 * math.expm1(diff),
                 lo=100 * math.expm1(diff - crit * se), hi=100 * math.expm1(diff + crit * se),
                 p=float(stats.ttest_ind(a, b, equal_var=False).pvalue))

    # 3) Controlled premium by distance band
    bands = pd.cut(d.distance_m, [-1, 250, 500, 750, 1000, 1500, np.inf], labels=BANDS)
    band_tbl = regress_bands(d, bands.astype(str), d.cluster_key)
    band_tbl.attrs["reference_n"] = int(bands.eq("1.5km 초과").sum())
    save_csv(band_tbl, "rq1_distance_bands.csv")

    # 4) District premiums: same specification fitted within each district
    pooled = regress_cluster(d, d.near.astype(float), d.cluster_key)
    rows = []
    for gu, sub in d.groupby("gu"):
        nn, nf = int(sub.near.sum()), int((~sub.near).sum())
        if min(nn, nf) < MIN_GROUP:
            rows.append(dict(gu=gu, n=len(sub), near_n=nn, far_n=nf, status="표본 부족"))
            continue
        r = regress_cluster(sub, sub.near.astype(float), sub.cluster_key)
        rows.append(dict(gu=gu, n=len(sub), near_n=nn, far_n=nf, status="추정", **r))
    by_gu = pd.DataFrame(rows)
    est = by_gu.loc[by_gu.status.eq("추정")].copy()
    w = 1 / est.se ** 2
    fixed = float((w * est.log_coef).sum() / w.sum())
    q = float((w * (est.log_coef - fixed) ** 2).sum())
    k = len(est)
    hetero = dict(districts=k, cochran_q=q, df=k - 1, p=float(stats.chi2.sf(q, k - 1)),
                  i2_pct=max(0., (q - (k - 1)) / q) * 100 if q > 0 else 0.,
                  positive=int((est.log_coef > 0).sum()),
                  positive_significant=int(((est.lo > 0)).sum()),
                  negative_significant=int(((est.hi < 0)).sum()))
    save_csv(by_gu, "rq1_by_district.csv")

    # 5) Money: controlled premium on a reference price and on the median trade
    median_amount = float(d.amount.median())
    money = []
    for label, price in (("10억 원 주택", 100000.), ("표본 중위 거래가", median_amount)):
        for ltv in (0.4, 0.5):
            money.append(dict(base=label, price_manwon=price, ltv=ltv,
                              premium_manwon=price * pooled["pct"] / 100,
                              premium_lo=price * pooled["lo"] / 100, premium_hi=price * pooled["hi"] / 100,
                              loan_gap_manwon=price * pooled["pct"] / 100 * ltv))
    save_csv(pd.DataFrame(money), "rq1_money.csv")

    result = dict(n=len(d), near=len(a), far=len(b), levene_brown_forsythe=dict(stat=float(levene.statistic),
                  p=float(levene.pvalue), sd_ratio_near_far=float(a.std() / b.std())),
                  shape=shape, welch=welch, controlled=pooled, heterogeneity=hetero,
                  fixed_effect_pct=100 * math.expm1(fixed), median_amount_manwon=median_amount,
                  band_reference_n=band_tbl.attrs["reference_n"])
    save_json("rq1_checks.json", result)
    draw_rq1(a, b, band_tbl, est.sort_values("pct"), pooled)
    return result


def draw_rq1(a, b, bands, est, pooled):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), layout="constrained")
    # Q-Q of each group against the normal distribution
    q = np.linspace(.001, .999, 333)
    z = stats.norm.ppf(q)
    for v, color, label in ((a, ACCENT, "역 500m 이내"), (b, INK, "500m 초과")):
        ax[0].plot(z, np.quantile((v - v.mean()) / v.std(), q), color=color, lw=2, label=label)
    ax[0].plot(z, z, color=MUTED, ls="--", lw=1)
    ax[0].set(title="로그 ㎡당가의 정규 Q–Q", xlabel="표준정규 분위수", ylabel="표준화 관측 분위수")
    ax[0].legend(frameon=False)
    # distance bands
    x = np.arange(len(bands))
    ax[1].bar(x, bands.pct, color=[ACCENT if v > 0 else INK for v in bands.pct], width=.62)
    ax[1].errorbar(x, bands.pct, yerr=[bands.pct - bands.lo, bands.hi - bands.pct], fmt="none", ecolor="#333", capsize=4, lw=1)
    for i, (v, hi) in enumerate(zip(bands.pct, bands.hi)):
        ax[1].text(i, hi + 1.2, f"{v:+.1f}%", ha="center", va="bottom", fontsize=10)
    ax[1].axhline(0, color="#555", lw=.8)
    ax[1].set_xticks(x, bands.band, rotation=0, fontsize=9)
    ax[1].set(title=f"역 거리별 ㎡당가 차이 (1.5km 초과 {bands.attrs.get('reference_n', 0):,}건 대비)", ylabel="%, 95% CI")
    # district forest plot
    y = np.arange(len(est))
    ax[2].errorbar(est.pct, y, xerr=[est.pct - est.lo, est.hi - est.pct], fmt="o", color=INK, ecolor=MUTED, ms=4, capsize=2)
    ax[2].axvline(pooled["pct"], color=ACCENT, lw=1.5, label=f"서울 전체 {pooled['pct']:+.1f}%")
    ax[2].axvline(0, color="#555", lw=.8, ls="--")
    ax[2].set_yticks(y, est.gu, fontsize=8.5)
    ax[2].set(title="자치구별 역세권(500m) 할증", xlabel="%, 95% CI")
    ax[2].legend(frameon=False, loc="lower right")
    for a_ in ax:
        tidy(a_)
    ax[2].grid(axis="x", alpha=.13)
    fig.savefig(OUT / "rq1_checks.png", dpi=150)
    plt.close(fig)


# ───────────────────────────── RQ2 ─────────────────────────────
def rq2_sample():
    """Same 60-day observable 2026 test set as inference.rq2."""
    pred = pd.read_csv(HERE.parent / "models/results/predictions.csv.gz", low_memory=False,
                       dtype={"lot": str, "cancelled": str})
    df = pred.loc[pred.split.eq("test")].copy()
    df["date"] = pd.to_datetime(df.date)
    cancel = pd.to_datetime(df.cancelled, errors="coerce")
    delay = (cancel - df.date).dt.days
    valid = df.date.le(SNAPSHOT - pd.Timedelta(days=60)) & ~(df.cancelled.notna() & (cancel.isna() | delay.lt(0)))
    df = df.loc[valid].copy()
    df["cancel60"] = delay[valid].between(0, 60)
    df["group"] = np.select([df.cancel60, df.deal_type.eq("직거래"), df.deal_type.eq("중개거래")],
                            ["해제(60일)", "직거래", "중개거래"], default="기타")
    return df


def rq2():
    df = rq2_sample()
    ref = json.loads((HERE.parent / "analysis/rq2.json").read_text(encoding="utf-8"))
    if len(df) != ref["n"] or int(df.cancel60.sum()) != ref["cancelled"]:
        raise ValueError("RQ2 sample differs from analysis/rq2.json")

    # 1) Decision table of the plan
    decisions = []
    for key, label in (("cancel_comparison", "해제 거래 vs 중개거래"), ("direct_comparison", "직거래 vs 중개거래")):
        c = ref[key]
        direction = c["diff"] > 0
        decisions.append(dict(comparison=label, n=c["n"], ref_n=c["ref_n"], median_pct=c["median"],
                              ref_median_pct=c["ref_median"], diff_pp=c["diff"], ci_lo=c["lo"], ci_hi=c["hi"],
                              p=c["p"], r=c["r"],
                              crit_direction=bool(direction), crit_p=bool(c["p"] < ALPHA_RQ2),
                              crit_r=bool(abs(c["r"]) >= MIN_R), crit_gap=bool(c["diff"] >= MIN_GAP_PP),
                              h1_supported=bool(direction and c["p"] < ALPHA_RQ2 and abs(c["r"]) >= MIN_R
                                                and c["diff"] >= MIN_GAP_PP),
                              reading=("가설 방향(고가)과 반대이며 실질 차이는 작다" if not direction and abs(c["r"]) < MIN_R
                                       else "가설 방향(고가)과 반대로 뚜렷하게 낮다" if not direction else "가설 방향")))
    save_csv(pd.DataFrame(decisions), "rq2_decision.csv")

    # 2) Residual-rate shape by group
    order = ["중개거래", "해제(60일)", "직거래"]
    rows = []
    for g in order:
        v = df.loc[df.group.eq(g), "residual_rate"] * 100
        rows.append(dict(group=g, n=len(v), median=v.median(), p10=v.quantile(.1), p25=v.quantile(.25),
                         p75=v.quantile(.75), p90=v.quantile(.9),
                         below_minus20_pct=(v <= -20).mean() * 100, above_plus20_pct=(v >= 20).mean() * 100))
    shape = pd.DataFrame(rows)
    save_csv(shape, "rq2_shape.csv")

    # 3) Quarterly consistency of the median gaps
    df["quarter"] = df.date.dt.to_period("Q").astype(str)
    q_rows = []
    for qtr, sub in df.groupby("quarter"):
        base = sub.loc[sub.group.eq("중개거래"), "residual_rate"].median()
        for g in ("해제(60일)", "직거래"):
            v = sub.loc[sub.group.eq(g), "residual_rate"]
            q_rows.append(dict(quarter=qtr, group=g, n=len(v),
                               gap_pp=(v.median() - base) * 100 if len(v) else np.nan))
    save_csv(pd.DataFrame(q_rows), "rq2_quarters.csv")

    # 4) Cancellation rate along residual-rate deciles (all deal types)
    df["decile"] = pd.qcut(df.residual_rate.rank(method="first"), 10, labels=range(1, 11)).astype(int)
    ladder = df.groupby("decile").agg(n=("cancel60", "size"), cancelled=("cancel60", "sum"),
                                      residual_lo=("residual_rate", "min"), residual_hi=("residual_rate", "max")).reset_index()
    ladder["cancel_rate_pct"] = ladder.cancelled / ladder.n * 100
    trend = stats.spearmanr(ladder.decile, ladder.cancel_rate_pct)
    top = df.residual_rate.rank(ascending=False, method="first") <= math.ceil(.05 * len(df))
    table = [[int((top & df.cancel60).sum()), int((top & ~df.cancel60).sum())],
             [int((~top & df.cancel60).sum()), int((~top & ~df.cancel60).sum())]]
    fisher = stats.fisher_exact(table, alternative="greater")
    save_csv(ladder, "rq2_cancel_ladder.csv")

    # Direct trades by year of the trade month already restricted to 2026; split by price band
    direct = df.loc[df.group.isin(["중개거래", "직거래"])].copy()
    direct["band"] = pd.qcut(direct.actual_ppm, 4, labels=["1분위(저가)", "2분위", "3분위", "4분위(고가)"])
    by_band = direct.groupby(["band", "group"], observed=True).residual_rate.median().unstack() * 100
    by_band["gap_pp"] = by_band["직거래"] - by_band["중개거래"]
    by_band["direct_n"] = direct.loc[direct.group.eq("직거래")].groupby("band", observed=True).size()
    save_csv(by_band.reset_index(), "rq2_direct_by_price.csv")

    result = dict(n=len(df), alpha=ALPHA_RQ2, min_r=MIN_R, min_gap_pp=MIN_GAP_PP,
                  decisions=decisions, shape=shape.to_dict(orient="records"),
                  top5=dict(n=int(top.sum()), cancelled=table[0][0], rate_pct=table[0][0] / top.sum() * 100,
                            rest_rate_pct=table[1][0] / (~top).sum() * 100,
                            lift=(table[0][0] / top.sum()) / (df.cancel60.mean()),
                            fisher_odds=float(fisher.statistic), fisher_p_greater=float(fisher.pvalue)),
                  ladder_spearman=dict(rho=float(trend.statistic), p=float(trend.pvalue)))
    save_json("rq2_checks.json", result)
    draw_rq2(df, order, ladder, pd.DataFrame(q_rows))
    return result


def draw_rq2(df, order, ladder, quarters):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")
    colors = {"중개거래": MUTED, "해제(60일)": INK, "직거래": ACCENT}
    bins = np.linspace(-50, 50, 81)
    for g in order:
        v = (df.loc[df.group.eq(g), "residual_rate"] * 100).clip(-50, 50)
        ax[0].hist(v, bins=bins, density=True, histtype="step", lw=2, color=colors[g],
                   label=f"{g} (중앙값 {v.median():+.1f}%)")
    ax[0].axvline(0, color="#555", lw=.8, ls="--")
    ax[0].set(title="잔차율 분포 (실거래가 ÷ 적정가 − 1)", xlabel="잔차율 %, ±50%에서 절단", ylabel="밀도")
    ax[0].legend(frameon=False, fontsize=9)
    for g in ("해제(60일)", "직거래"):
        s = quarters.loc[quarters.group.eq(g)]
        ax[1].plot(s.quarter, s.gap_pp, marker="o", color=colors[g], lw=2, label=g)
    ax[1].axhline(0, color="#555", lw=.8)
    ax[1].axhline(MIN_GAP_PP, color=MUTED, lw=1, ls="--")
    ax[1].text(0, MIN_GAP_PP + .4, "가설 판단 기준 +2%p", fontsize=9, color="#666")
    ax[1].set(title="분기별 중앙값 차이 (중개거래 대비)", ylabel="%p")
    ax[1].legend(frameon=False)
    ax[2].bar(ladder.decile, ladder.cancel_rate_pct, color=[ACCENT if d == 10 else INK for d in ladder.decile], width=.7)
    ax[2].axhline(ladder.cancelled.sum() / ladder.n.sum() * 100, color=MUTED, ls="--", lw=1, label="전체 해제율")
    ax[2].set_xticks(ladder.decile, [f"{d}" for d in ladder.decile])
    ax[2].set(title="잔차율 10분위별 60일 내 해제율", xlabel="잔차율 분위 (10 = 적정가보다 가장 비쌈)", ylabel="%")
    ax[2].legend(frameon=False)
    for a in ax:
        tidy(a)
    fig.savefig(OUT / "rq2_checks.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    set_font()
    r1 = rq1()
    print("rq1 checks complete", json.dumps(r1["heterogeneity"], ensure_ascii=False), flush=True)
    r2 = rq2()
    print("rq2 checks complete", json.dumps(r2["top5"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
