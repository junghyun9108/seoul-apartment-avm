"""Statistical inference and audit tables for the Seoul apartment project.

Run with Python from any directory. Input/output folders are relative to this file.
"""
from pathlib import Path
import argparse
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
SNAPSHOT = pd.Timestamp("2026-12-08")


def save_json(name, obj):
    def as_python(v):
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, default=as_python,
                                      allow_nan=False, indent=2), encoding="utf-8")


def save_csv(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def trades():
    frame = pd.read_csv(ROOT / "trades/trades.csv.gz", low_memory=False,
                        dtype={"lot": str, "cancelled": str})
    frame["row_id"] = np.arange(len(frame))
    for col in ["area", "floor", "year", "amount"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["date"] = pd.to_datetime(frame.date)
    frame["ppm"] = frame.amount / frame.area
    return frame


def in_scope(df):
    return df.area.ge(20) & df.amount.ge(5000)


def eda():
    raw = trades()
    base = raw.loc[in_scope(raw) & raw.cancelled.isna()].copy()
    base["month"] = base.date.dt.strftime("%Y-%m")
    base["age"] = base.date.dt.year - base.year
    groups = base.groupby("month")
    monthly = groups.agg(n=("amount", "size"), med_ppm=("ppm", "median"),
                         med_amount=("amount", "median")).reset_index()
    save_csv(monthly, "monthly.csv")
    save_csv(base.groupby("gu").agg(n=("amount", "size"), median_ppm=("ppm", "median"),
               p25=("ppm", lambda v: v.quantile(.25)),
               p75=("ppm", lambda v: v.quantile(.75))).reset_index(), "districts.csv")
    md = raw.deal_type.fillna("미상")
    missing = raw.name.fillna("").astype(str).str.strip().isin(["", "-"])
    ct = pd.crosstab(md, missing)
    table = ct.to_numpy()
    miss_test = (float(stats.chi2_contingency(table).pvalue)
                 if min(table.shape) > 1 else None)
    save_csv(ct.reset_index(), "missing_name_by_type.csv")
    save_json("eda.json", dict(raw=len(raw), gu=raw.gu.nunique(),
             dates=[str(raw.date.min().date()), str(raw.date.max().date())],
             in_scope=int(in_scope(raw).sum()), uncancelled=len(base),
             low_area=int(raw.area.lt(20).sum()), low_amount=int(raw.amount.lt(5000).sum()),
             cancelled=int(raw.cancelled.notna().sum()), missing_name=int(missing.sum()),
             missing_name_chi2_p=miss_test, median_amount=float(base.amount.median()),
             median_ppm=float(base.ppm.median()), deal_types=md.value_counts().to_dict(),
             annual=raw.groupby(raw.date.dt.year).size().to_dict()))


def regress_cluster(d, feature, groups):
    # Quarterly and district fixed effects are nuisance parameters. Two model
    # specifications estimate the threshold contrast and the continuous slope.
    controls = pd.DataFrame({"constant": 1., "exposure": feature, "area": d.area,
                             "age": d.date.dt.year - d.year, "floor": d.floor})
    dummies = pd.get_dummies(pd.DataFrame({"gu": d.gu.astype(str),
                              "quarter": d.date.dt.to_period("Q").astype(str)}), drop_first=True)
    X = pd.concat([controls, dummies], axis=1).to_numpy(dtype="float64")
    y = np.log(d.ppm.to_numpy())
    inv = np.linalg.pinv(X.T @ X)
    beta = inv @ (X.T @ y)
    error = y - X @ beta
    ids = pd.factorize(groups)[0]
    g, n, k = ids.max() + 1, *X.shape
    # Cluster-robust standard errors for the exposure coefficient using its
    # influence weights (the corresponding row of the sandwich covariance).
    cluster_scores = np.bincount(ids, weights=(X @ inv[:, 1]) * error)
    se = float(np.sqrt(cluster_scores @ cluster_scores * (g / (g-1)) * ((n-1)/(n-k))))
    crit = stats.t.ppf(.975, g-1)
    b = beta[1]
    return dict(log_coef=float(b), pct=float(100*np.expm1(b)),
                lo=float(100*np.expm1(b-crit*se)), hi=float(100*np.expm1(b+crit*se)),
                p=float(2*stats.t.sf(abs(b/se), g-1)), clusters=int(g), se=se,
                r2=float(1 - np.sum(error**2) / np.sum((y-y.mean())**2)))


def rq1():
    trade = trades()
    geo = pd.read_csv(ROOT / "geo/trade_geo.csv.gz", low_memory=False)
    if geo.row_id.duplicated().any() or not np.array_equal(np.sort(geo.row_id), trade.row_id):
        raise ValueError("Coordinate records must align with every source row.")
    clean = trade.loc[in_scope(trade) & trade.cancelled.isna()].copy()
    df = clean.merge(geo, on="row_id", validate="one_to_one", suffixes=("", "_geo"))
    ok = df.distance_m.notna() & df.year.between(1850, df.date.dt.year) & df.floor.notna()
    d = df.loc[ok].copy()
    if d.empty:
        save_json("rq1.json", dict(status="no eligible matched coordinates", eligible=len(clean)))
        return
    by_gu = df.assign(matched=ok).groupby("gu")["matched"].agg(["sum","size","mean"])
    save_csv(by_gu.reset_index(), "rq1_coverage.csv")
    near = d.distance_m.le(500)
    a, b = np.log(d.loc[near,"ppm"]), np.log(d.loc[~near,"ppm"])
    pooled = math.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var())/(len(a)+len(b)-2))
    welch = stats.ttest_ind(a,b,equal_var=False)
    cluster_key = (d["complex_key"].fillna("") if "complex_key" in d else pd.Series("", index=d.index))
    fallback = d.gu.astype(str)+"|"+d.dong.astype(str)+"|"+d.lot.astype(str)+"|"+d.name.astype(str)
    cluster_key = cluster_key.where(cluster_key.astype(str).str.len().gt(0), fallback)
    result = dict(eligible=len(clean), matched=len(d), near=int(near.sum()), far=int((~near).sum()),
                  near_med_ppm=float(d.loc[near,"ppm"].median()),
                  far_med_ppm=float(d.loc[~near,"ppm"].median()),
                  d=float((a.mean()-b.mean())/pooled), welch_p=float(welch.pvalue),
                  mw_p=float(stats.mannwhitneyu(a,b,method="asymptotic").pvalue),
                  binary=regress_cluster(d, near.astype(float), cluster_key),
                  per_km=regress_cluster(d,d.distance_m/1000,cluster_key))
    save_json("rq1.json",result)


def compare_groups(df, candidate, control):
    a, b = df.loc[candidate], df.loc[control]
    if min(len(a),len(b)) < 2:
        return dict(n=len(a), ref_n=len(b), status="insufficient")
    u = stats.mannwhitneyu(a.residual_rate, b.residual_rate, method="asymptotic",
                          alternative="two-sided", use_continuity=False)
    na, nb = len(a), len(b)
    pool = pd.concat([a,b]).sort_values("residual_rate", kind="stable")
    key = pool.gu.fillna("") + "|" + pool.dong.fillna("") + "|" + pool.lot.fillna("").astype(str) + "|" + pool.name.fillna("")
    code, levels = pd.factorize(key)
    ia = pool.index.isin(a.index)
    va, vb = pool.residual_rate.to_numpy()[ia], pool.residual_rate.to_numpy()[~ia]
    ca, cb = code[ia], code[~ia]
    rng = np.random.default_rng(42)
    def weighted_median(v, c, w):
        counts = np.cumsum(w[c])
        total = counts[-1]
        if not total:
            return np.nan
        j,k = np.searchsorted(counts, [(total-1)//2+1,total//2+1])
        return (v[j]+v[k])/2
    boots = []
    for _ in range(1000):
        weights = np.bincount(rng.integers(len(levels),size=len(levels)),minlength=len(levels))
        boots.append(weighted_median(va,ca,weights)-weighted_median(vb,cb,weights))
    lo,hi = np.nanquantile(boots,[.025,.975])*100
    # Tie-corrected Mann-Whitney z statistic; unlike inversion of a p-value,
    # this stays finite even when p underflows to zero.
    n = na+nb
    freq = pool.residual_rate.value_counts().to_numpy(dtype=float)
    var = na*nb/12 * (n+1-np.sum(freq**3-freq)/(n*(n-1)))
    z = (u.statistic-na*nb/2)/np.sqrt(var)
    return dict(n=na, ref_n=nb, median=float(100*np.median(va)),
                ref_median=float(100*np.median(vb)), diff=float(100*(np.median(va)-np.median(vb))),
                lo=float(lo),hi=float(hi), p=float(u.pvalue), r=float(z/math.sqrt(n)),
                bootstrap_valid=int(np.isfinite(boots).sum()))


def rq2():
    pred = pd.read_csv(ROOT / "models/results/predictions.csv.gz",low_memory=False,
                       dtype={"lot":str,"cancelled":str})
    df = pred.loc[pred.split.eq("test")].copy()
    assert df.row_id.is_unique and np.allclose(df.actual_ppm/df.pred_ppm-1,df.residual_rate,atol=1e-5)
    df["date"] = pd.to_datetime(df.date)
    cancel = pd.to_datetime(df.cancelled,errors="coerce")
    delay = (cancel-df.date).dt.days
    valid = df.date.le(SNAPSHOT-pd.Timedelta(days=60)) & ~(df.cancelled.notna() & (cancel.isna()|delay.lt(0)))
    df = df.loc[valid].copy()
    df["cancel60"] = delay[valid].between(0,60)
    direct = df.deal_type.eq("직거래")
    control = ~df.cancel60 & df.deal_type.eq("중개거래")
    cancelled = compare_groups(df,df.cancel60,control)
    direct_test = compare_groups(df,~df.cancel60 & direct,control)
    ranked = df.sort_values(["residual_rate","row_id"],ascending=[False,True])
    top = ranked.head(math.ceil(.05*len(df)))
    flagged = (df.actual_ppm<df.lower_ppm)|(df.actual_ppm>df.upper_ppm)
    snap = dict(n=len(df), cancelled=int(df.cancel60.sum()), late=int(delay[valid].gt(60).sum()),
                excluded=int((~valid).sum()), direct_cancel=int((direct&df.cancel60).sum()),
                top_n=len(top), top_c=int(top.cancel60.sum()), precision=float(top.cancel60.mean()),
                prevalence=float(df.cancel60.mean()),
                recall=float(top.cancel60.sum()/df.cancel60.sum()) if df.cancel60.sum() else None,
                flagged=int(flagged.sum()), high_flagged=int(df.actual_ppm.gt(df.upper_ppm).sum()),
                cancel_comparison=cancelled, direct_comparison=direct_test)
    # Price evaluations use uncancelled cases, consistently with the model scorecard.
    cmp = df.loc[df.cancelled.isna()]
    snap.update(price_n=len(cmp),over_final=int((cmp.pred_ppm > 1.10*cmp.actual_ppm).sum()),
                over_baseline=int((cmp.baseline_ppm > 1.10*cmp.actual_ppm).sum()))
    keep = ["row_id","date","gu","dong","name","lot","area","floor","amount","pred_amount","lower_amount",
            "upper_amount","residual_rate","cancel60","deal_type","history_n","baseline_level"]
    review = ranked.head(50)[keep].copy()
    review["검토항목"] = np.where(review.history_n.eq(0),"동일 단지·면적대 비교 거래 부재",
                               "과거 비교 가격·층·면적 확인")
    review["검토상태"] = "자동 추출 · 수기 판독 전"
    save_csv(review,"review50.csv")
    # Illustrative typical and upper-tail cases chosen by rank without browsing outcomes.
    ranks = [int((len(ranked)-1)*.5), max(0, math.ceil(.05*len(ranked))-1)]
    save_csv(ranked.iloc[ranks][keep].assign(case=["잔차 중앙","고가 상위 5% 경계"]),"cases.csv")
    save_json("rq2.json",snap)


def case_review():
    sample = pd.read_csv(OUT/"cases.csv", dtype={"lot":str}, parse_dates=["date"])
    review = pd.read_csv(OUT/"review50.csv", dtype={"lot":str}, parse_dates=["date"])
    raw = trades()
    raw = raw.loc[in_scope(raw)].copy()
    raw["cancel_date"] = pd.to_datetime(raw.cancelled)
    def area_band(v):
        return np.select([v <= 60, v <= 85], [0,1], default=2)
    raw["band"] = area_band(raw.area)
    scans, comps = [], []
    targets = pd.concat([sample,review]).drop_duplicates("row_id")
    for case in targets.itertuples():
        pool = raw.loc[raw.gu.eq(case.gu) & raw.dong.eq(case.dong) & raw.name.eq(case.name)
                & raw.lot.eq(str(case.lot)) & raw.band.eq(area_band(np.array([case.area]))[0])
                & raw.date.between(case.date-pd.DateOffset(months=6),case.date-pd.Timedelta(days=31))
                & (raw.cancel_date.isna() | raw.cancel_date.ge(case.date))].sort_values(["date","row_id"],ascending=[False,True])
        obs = case.amount / case.area
        scans.append(dict(row_id=case.row_id, comparable_n=len(pool),
                prior_median_ppm=pool.ppm.median() if len(pool) else np.nan,
                above_comp_max=bool(obs>pool.ppm.max()) if len(pool) else None,
                field_check="원천 계약 이력과 교차 확인",human_review="미실시"))
        if case.row_id in sample.row_id.values:
            for p in pool.head(3).itertuples():
                comps.append(dict(target_row_id=case.row_id, prior_date=p.date.date(),
                    area=p.area, floor=p.floor,amount=p.amount, ppm=p.ppm))
    counts = pd.DataFrame(scans)
    save_csv(review.merge(counts,on="row_id",validate="one_to_one"),"review50_checked.csv")
    save_csv(pd.DataFrame(comps,columns=["target_row_id","prior_date","area","floor","amount","ppm"]),"case_comparables.csv")


def subgroup():
    pred = pd.read_csv(ROOT/"models/results/predictions.csv.gz",low_memory=False)
    geo = pd.read_csv(ROOT/"geo/trade_geo.csv.gz",low_memory=False)
    pred = pred.drop(columns=["households"],errors="ignore").merge(
        geo.loc[:, ["row_id","households"]],on="row_id",validate="one_to_one")
    p = pred.loc[pred.split.eq("test") & pred.cancelled.isna()].copy()
    h = pd.to_numeric(p.households,errors="coerce")
    p["규모"] = np.select([h.gt(0)&h.lt(300), h.between(300,999), h.ge(1000)],
                        ["300세대 미만","300~999세대","1,000세대 이상"],default="미확인")
    p["연식"] = pd.cut(pd.to_datetime(p.date).dt.year-p.year,[-np.inf,9,29,np.inf],labels=["10년 미만","10~29년","30년 이상"])
    p["실거래 단가"] = np.where(p.actual_ppm >= p.actual_ppm.quantile(.9),"상위 10%","기타 90%")
    rows=[]
    for field in ["규모","연식","실거래 단가"]:
        for name, g in p.groupby(field,observed=True):
            err = abs(g.amount-g.pred_amount)/g.amount
            rows.append(dict(group=field,category=name,n=len(g),mape=err.mean()*100,
                hit=(err<=.1).mean()*100,coverage=g.actual_ppm.between(g.lower_ppm,g.upper_ppm).mean()*100))
    save_csv(pd.DataFrame(rows),"extra_segments.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps",nargs="+",choices=["eda","rq1","rq2","cases","subgroup"])
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    for step in args.steps:
        {"eda":eda,"rq1":rq1,"rq2":rq2,"cases":case_review,"subgroup":subgroup}[step]()
        print(step,"complete",flush=True)
