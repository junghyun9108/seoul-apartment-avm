"""Prepare exact transaction-to-complex links and period-specific station distances."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
TRADES = HERE.parent / "trades" / "trades.csv.gz"


def norm(text):
    return re.sub(r"[^0-9a-z가-힣]", "", unicodedata.normalize("NFKC", str(text)).lower())


def apt_name(text):
    return norm(text).removesuffix("아파트")


def parcel(text):
    # Read explicit numeric parcels only, without guessing from a road address or building name.
    text = str(text).replace(" ", "")
    m = re.fullmatch(r"(?:.*?[동리])?(산?)(\d{1,5})(?:-(\d{1,5}))?(?:번지)?", text)
    if not m:
        return ""
    return m[1] + str(int(m[2])) + (("-" + str(int(m[3]))) if m[3] and int(m[3]) else "")


def read_public(name):
    return pd.read_csv(RAW / name, encoding="cp949", dtype=str, keep_default_na=False)


def complexes():
    raw = read_public("complexes.csv")
    fields = {"k-아파트코드":"complex_key", "k-아파트명":"name", "주소(시군구)":"gu", "주소(읍면동)":"dong",
              "나머지주소":"lot", "k-사용검사일-사용승인일":"approval", "k-전체세대수":"households",
              "좌표X":"lon", "좌표Y":"lat", "k-단지분류(아파트,주상복합등등)":"category"}
    df = raw[list(fields)].rename(columns=fields)
    df["lot"] = df.lot.map(parcel)
    df["approval"] = pd.to_datetime(df.approval.str.slice(0,10), errors="coerce")
    for column in ("lat","lon","households"):
        df[column] = pd.to_numeric(df[column].str.replace(",",""), errors="coerce")
    df.loc[df.households <= 0,"households"] = np.nan
    ok = df.lat.between(37.4,37.72) & df.lon.between(126.75,127.2)
    df.loc[~ok,["lat","lon"]] = np.nan
    df["name_key"] = df.name.map(apt_name)
    df["approval_year"] = df.approval.dt.year
    if df.complex_key.duplicated().any():
        raise ValueError("Duplicate public complex ID")
    return df


def route_name(text):
    route = str(text).replace(" ","")
    return {"경의중앙선":"경의선", "9호선2단계":"9호선(연장)", "9호선2~3단계":"9호선(연장)",
            "7호선(인천)":"7호선"}.get(route,route)


def station_name(text):
    return norm(str(text).split("(")[0])


def operating_stations():
    master = read_public("station_master.csv")
    master.columns = ["station_id","station","line","lat","lon"]
    for column in ("lat","lon"):
        master[column] = pd.to_numeric(master[column],errors="coerce")
    master = master.loc[master.lat.between(37.27,37.85) & master.lon.between(126.60,127.36)].copy()
    master["route_key"] = master.line.map(route_name)
    master["stop_key"] = master.station.map(station_name)
    ride = read_public("monthly_ridership.csv")
    ride["route_key"] = ride["호선명"].map(route_name)
    ride["stop_key"] = ride["지하철역"].map(station_name)
    fields = ["유임승차인원","무임승차인원","유임하차인원","무임하차인원"]
    positive = ride[fields].apply(lambda c: pd.to_numeric(c,errors="coerce")).sum(axis=1)>0
    use = ride.loc[positive, ["사용월","route_key","stop_key"]].drop_duplicates()
    # A previous month with actual station passenger traffic provides historical operating evidence.
    seen = master.merge(use, on=["route_key","stop_key"],how="inner")
    return master, {k:g for k,g in seen.groupby("사용월")}


def link_complexes(tr, cx):
    keys = ["gu","dong","name","lot","year"]
    dedup = tr[keys].drop_duplicates().copy()
    dedup["name_key"] = dedup.name.map(apt_name)
    dedup["lot_key"] = dedup.lot.map(parcel)
    # A common parcel may host multiple marketed complexes. Do not allocate size across them.
    multiplicity = dedup.groupby(["gu","dong","lot_key"]).name_key.nunique().to_dict()
    by_name, by_lot = defaultdict(list),defaultdict(list)
    for i,c in cx.iterrows():
        if c.name_key:
            by_name[c.gu,c.dong,c.name_key].append(i)
        if c.lot:
            by_lot[c.gu,c.dong,c.lot].append(i)
    matched, reason = [],[]
    for row in dedup.itertuples():
        pos = (row.gu,row.dong)
        n = by_name[pos+(row.name_key,)]
        p = by_lot[pos+(row.lot_key,)]
        both = set(n) & set(p)
        method, idx = "unmatched", None
        if len(both) == 1:
            method, idx = "name_and_lot", next(iter(both))
        elif len(n) == 1 and (not row.lot_key or not cx.at[n[0],"lot"] or cx.at[n[0],"lot"] == row.lot_key):
            method, idx = "unique_name", n[0]
        elif len(p) == 1 and not n and multiplicity.get(pos+(row.lot_key,)) == 1:
            method, idx = "unique_parcel_and_year",p[0]
        if idx is not None:
            cy = cx.at[idx,"approval_year"]
            ty = pd.to_numeric(row.year, errors="coerce")
            if (not np.isnan(cy) and pd.notna(ty) and abs(cy-ty)>1) or (
                method=="unique_parcel_and_year" and (np.isnan(cy) or pd.isna(ty))
            ):
                method, idx = "approval_year_conflict", None
        matched.append(None if idx is None else cx.at[idx,"complex_key"])
        reason.append(method)
    dedup["complex_key"],dedup["match_method"] = matched,reason
    return tr.merge(dedup[keys+["complex_key","match_method"]],on=keys,how="left",validate="many_to_one",sort=False)


def distance_table(cx, months, by_month):
    available = cx.dropna(subset=["lat","lon"])
    lat,lon = np.radians(available[["lat","lon"]].values).T
    output = []
    for m in sorted(months):
        current = date.fromisoformat(m+"-01")
        prev = current-timedelta(days=1)
        obs = by_month[prev.strftime("%Y%m")]
        slat,slon = np.radians(obs[["lat","lon"]].values).T
        # Great-circle distance in metres between the source complex and station points.
        h = (np.sin((slat[None,:]-lat[:,None])/2)**2
             + np.cos(lat[:,None])*np.cos(slat[None,:])*np.sin((slon[None,:]-lon[:,None])/2)**2)
        closest = h.argmin(axis=1)
        meters = 12_742_017.6*np.arcsin(np.sqrt(np.clip(h[np.arange(len(h)),closest],0,1)))
        output.append(pd.DataFrame({"complex_key":available.complex_key.values,"month":m,
                                    "distance_m":meters.round(1),"station":obs.station.to_numpy()[closest],
                                    "station_line":obs.line.to_numpy()[closest], "station_entries":len(obs)}))
    return pd.concat(output,ignore_index=True)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def main():
    cx = complexes()
    master, by_month = operating_stations()
    tr = pd.read_csv(TRADES, dtype=str,keep_default_na=False,usecols=["row_id","date","gu","dong","name","lot","year"])
    tr.rename(columns={"row_id":"trade_row_id"},inplace=True)
    tr["row_id"] = np.arange(len(tr))
    tr["month"] = tr.date.str.slice(0,7)
    geo = link_complexes(tr,cx)
    geo = geo.merge(cx[["complex_key","approval","lat","lon","households"]],on="complex_key",how="left",validate="many_to_one",sort=False)
    premature = pd.to_datetime(geo.date) < geo.approval
    geo.loc[premature,["complex_key","lat","lon","households"]] = np.nan
    geo.loc[premature,"match_method"] = "before_approval"
    distances = distance_table(cx,tr.month.unique(),by_month)
    geo = geo.merge(distances,on=["complex_key","month"],how="left",validate="many_to_one",sort=False)
    assert np.array_equal(geo.row_id,np.arange(len(tr)))
    assert geo.trade_row_id.is_unique
    assert (geo.distance_m.dropna() >= 0).all()
    assert len(geo)==len(tr)
    fields=["row_id","trade_row_id","distance_m","station","station_line","households","complex_key","lat","lon","match_method"]
    output = HERE/"trade_geo.csv.gz"
    geo[fields].to_csv(output,index=False,encoding="utf-8",compression={"method":"gzip","compresslevel":5,"mtime":0})
    cx.drop(columns=["name_key","approval_year"]).to_csv(HERE/"complexes.csv",index=False,encoding="utf-8-sig")
    monthly = distances.groupby("month").station_entries.first()
    geo.groupby("gu").agg(trades=("row_id","size"),located=("distance_m","count"),households_known=("households","count")).to_csv(HERE/"coverage_by_gu.csv",encoding="utf-8-sig")
    dist_count = int(geo.distance_m.notna().sum())
    report = {"raw_complexes":len(cx), "with_coords":int(cx.lat.notna().sum()), "raw_station_master":len(read_public("station_master.csv")),
              "regional_station_entries":len(master), "min_max_active_station_entries":[int(monthly.min()),int(monthly.max())],
              "trade_rows":len(tr),"distance_rows":dist_count,"matched_share":round(dist_count/len(tr),6),
              "within_500m_rows":int((geo.distance_m<=500).sum()),"matched_complexes":geo.loc[geo.distance_m.notna(),"complex_key"].nunique(),
              "match_method_counts":geo.match_method.value_counts().to_dict(),"source_sha256":{p.name:sha(p) for p in RAW.iterdir() if p.is_file()},
              "trades_sha256":sha(TRADES),"trade_geo_sha256":sha(output)}
    (HERE/"quality.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
