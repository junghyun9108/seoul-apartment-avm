"""Trace the preselected 50 residual flags to independent raw workbook rows."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "trades" / "work" / "deps"))
import xlrd


def sha(data):
    return hashlib.sha256(data).hexdigest()


def field(v):
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def ymd(v):
    return str(v).replace("-","")


def rank_group_summary(ranked):
    """Summarize each ten consecutive ranks using medians and counts only."""
    def metrics(frame):
        return {
            "n": len(frame),
            "median_residual": round(100 * frame.residual_rate.median(), 4),
            "median_actual": round(frame.amount.median() / 10000, 4),
            "median_prediction": round(frame.pred_amount.median() / 10000, 4),
            "no_history": int(frame.history_n.eq(0).sum()),
            "above_interval": int(frame.amount.gt(frame.upper_amount).sum()),
        }
    groups = {"all": metrics(ranked)}
    for group, start in enumerate(range(0, len(ranked), 10)):
        groups[str(group)] = metrics(ranked.iloc[start:start+10])
    return groups


def main():
    pred = pd.read_csv(ROOT/"models/results/predictions.csv.gz", dtype={"lot":str,"year":"string"}, keep_default_na=False)
    reviewed = pd.read_csv(ROOT/"analysis/review50_checked.csv", dtype={"lot":str},keep_default_na=False)
    source = pd.read_csv(ROOT/"trades/trades.csv.gz",dtype={"lot":str,"year":"string"},keep_default_na=False)
    geo = pd.read_csv(HERE/"trade_geo.csv.gz",usecols=["row_id","trade_row_id","distance_m","match_method"])
    manifest = {entry["file"]:entry for entry in json.loads((ROOT/"trades/raw_manifest.json").read_text("utf-8"))}
    assert reviewed.row_id.is_unique and len(reviewed) == 50
    test = pred.loc[pred.split.eq("test")].copy()
    cd = pd.to_datetime(test.cancelled,errors="coerce")
    td = pd.to_datetime(test.date)
    valid = td.le(pd.Timestamp("2026-12-08")-pd.Timedelta(days=60)) & (test.cancelled.eq("") | cd.ge(td))
    top = test.loc[valid].sort_values(["residual_rate","row_id"],ascending=[False,True]).head(50).reset_index(drop=True)
    assert np.array_equal(top.row_id,reviewed.row_id)
    assert np.array_equal(source.iloc[top.row_id].row_id, top.source_row_id)
    assert np.array_equal(geo.iloc[top.row_id].trade_row_id, top.source_row_id)
    assert top.source_row_id.is_unique
    workbooks = {}
    records, hashes = [],{}
    source["date_t"] = pd.to_datetime(source.date)
    source["cancel_t"] = pd.to_datetime(source.cancelled,errors="coerce")
    source["band"] = np.select([source.area.le(60), source.area.le(85)],[0,1],default=2)
    source["ppm"] = source.amount/source.area
    eligible = source.loc[source.area.ge(20)&source.amount.ge(5000)].copy()
    grouped = eligible.groupby(["gu","dong","lot","name"],sort=False)
    rank_by_key = top.groupby(["gu","dong","lot","name"],dropna=False).size()
    for idx,v in enumerate(top.itertuples()):
        filename, line = v.source_row_id.split(":")
        if filename not in workbooks:
            xls = ROOT/"trades/raw"/(filename+".xls")
            buf = xls.read_bytes()
            hashes[xls.name] = sha(buf)
            assert hashes[xls.name] == manifest[xls.name]["sha256"]
            workbooks[filename] = xlrd.open_workbook(file_contents=buf).sheet_by_index(0)
        sh = workbooks[filename]
        raw = dict(zip(sh.row_values(0),[field(a) for a in sh.row_values(int(line)-1)]))
        raw_digest = sha(json.dumps(raw,ensure_ascii=False,separators=(",",":")).encode())
        checks = {
            "address": raw["시군구"]==v.gu+" "+v.dong, "parcel":raw["번지"]==v.lot,
            "name":raw["건물명"]==v.name, "date":raw["계약일"]==ymd(v.date),
            "floor":float(raw["층"])==v.floor,"year":float(raw["건축년도"])==float(v.year),
            "area":np.isclose(float(raw["건물전용면적(㎡)"]),v.area,rtol=0,atol=1e-7),
            "amount":float(raw["거래금액(만원)"].replace(",",""))==v.amount,
            "cancelled":raw["계약해제일"]==ymd(v.cancelled),
            "deal_type":raw["거래유형"]==v.deal_type,
        }
        assert all(checks.values()), (v.source_row_id,checks)
        q = reviewed.iloc[idx]
        for col in ["gu","dong","name","lot","date","deal_type"]:
            assert q[col] == getattr(v,col), (v.source_row_id,col)
        for col in ["floor","area","amount","pred_amount","lower_amount","upper_amount","residual_rate"]:
            np.testing.assert_allclose(q[col],getattr(v,col),rtol=1e-8)
        ppm = v.amount/v.area
        np.testing.assert_allclose(v.residual_rate, ppm/v.pred_ppm-1,rtol=2e-8,atol=2e-8)
        np.testing.assert_allclose(v.pred_amount, v.area*v.pred_ppm,rtol=2e-8)
        day = pd.Timestamp(v.date)
        cancelled = pd.Timestamp(v.cancelled) if v.cancelled else None
        delay = (cancelled-day).days if cancelled is not None else None
        assert bool(q.cancel60)==(delay is not None and 0<=delay<=60)
        key = (v.gu,v.dong,v.lot,v.name)
        cx = grouped.get_group(key)
        band = int(v.area>60)+int(v.area>85)
        snapshot_known = cx.cancel_t.isna() | cx.cancel_t.ge(day)
        past = cx.loc[cx.band.eq(band) & snapshot_known & cx.date_t.lt(day)]
        prior6 = past.loc[past.date_t.between(day-pd.DateOffset(months=6),day-pd.Timedelta(days=31))]
        recent = past.loc[past.date_t.ge(day-pd.Timedelta(days=30))]
        assert len(prior6) == v.history_n == q.comparable_n
        same = cx.loc[cx.date.eq(v.date)&cx.floor.eq(v.floor)&cx.area.eq(v.area)&cx.amount.eq(v.amount)]
        shared = len(same)>1
        reason = []
        if prior6.empty:
            reason.append("단지·면적대 6개월 가용 비교 이력 없음")
        if not recent.empty and prior6.empty:
            reason.append("선행 30일에만 최근 비교 후보 존재")
        if shared:
            reason.append("같은 공개 조건의 원자료 행 상태 비교")
        if rank_by_key[key]>1:
            reason.append("같은 단지 여러 후보의 반복 오차 점검")
        if delay is not None:
            reason.append("원자료 해제일과 관찰기간 경계 점검")
        if pd.isna(geo.iloc[v.row_id].distance_m):
            reason.append("단지 좌표 미확인")
        if not prior6.empty and ppm>prior6.ppm.max():
            reason.append("가용 비교 이력의 최고 단가 초과")
        records.append(dict(rank=idx+1,row_id=v.row_id,source_row_id=v.source_row_id,source_row_sha256=raw_digest,
                date=v.date,gu=v.gu,dong=v.dong,name=v.name,lot=v.lot,area=v.area,floor=v.floor,year=v.year,
                amount_manwon=v.amount,predicted_manwon=v.pred_amount,actual_vs_prediction_pct=round(100*v.residual_rate,3),
                direct=(v.deal_type=="직거래"),cancelled=v.cancelled,cancel_days=delay,cancel60=bool(q.cancel60),
                geo_status=geo.iloc[v.row_id].match_method,geo_located=pd.notna(geo.iloc[v.row_id].distance_m),
                prior6_eligible=len(prior6),recent30_hindsight_n=len(recent),all_prior_hindsight_n=len(past),
                same_public_signature_rows=len(same),
                same_signature_snapshot_cancel_statuses=same.cancelled.nunique(),
                competition_top50_at_complex=int(rank_by_key[key]),
                source_fields_verified=sum(checks.values()),review_basis=" / ".join(reason),
                substantive_human_judgment="UNVERIFIED"))
    table = pd.DataFrame(records)
    table["cancel_days"] = pd.array(table.cancel_days,dtype="Int64")
    table.to_csv(HERE/"review_validation.csv",encoding="utf-8-sig",index=False)
    repeated = rank_by_key.sort_values(ascending=False)
    rows = {
        "checked":len(table),"verified_source_fields_per_row":len(checks),"verified_top50_ranking":True,
        "input_file_sha256":{p.name:sha(p.read_bytes()) for p in
            [ROOT/"analysis/review50_checked.csv",ROOT/"models/results/predictions.csv.gz",ROOT/"trades/trades.csv.gz"]},
        "verified_original_workbooks":hashes,"substantive_human_judgment":"UNVERIFIED",
        "actual_gt_interval_upper_rows":int((top.actual_ppm>top.upper_ppm).sum()),"direct_rows":int(table.direct.sum()),
        "public_cancelled_as_of_snapshot":int(table.cancelled.ne("").sum()),
        "cancelled_by_day60":int(table.cancel60.sum()),"cancelled_later_than60":int(table.cancel_days.gt(60).sum()),
        "missing_comparable_6m":int(table.prior6_eligible.eq(0).sum()),
        "missing_6m_but_has_last_30d_in_hindsight":int((table.prior6_eligible.eq(0)&table.recent30_hindsight_n.gt(0)).sum()),
        "never_seen_earlier_in_same_band":int(table.all_prior_hindsight_n.eq(0).sum()),
        "geo_unmatched":int((~table.geo_located).sum()), "distinct_complex_identities":len(repeated),
        "complexes_with_two_or_more_flags":int(repeated.gt(1).sum()),
        "rows_at_these_complexes":int(repeated[repeated.gt(1)].sum()),
        "highest_repetition":[{"gu":k[0],"dong":k[1],"lot":k[2],"name":k[3],"n":int(n)}
                              for k,n in repeated[repeated.gt(1)].items()],
        "flag_rows_sharing_same_signature_in_source":int(table.same_public_signature_rows.gt(1).sum()),
        "flag_rows_sharing_signature_with_different_cancellation_dates":int(table.same_signature_snapshot_cancel_statuses.gt(1).sum()),
        "examples_rank": [1,16,17,20],
        "notes":["6개월 가용 비교는 계약일 6개월 전부터 31일 전까지, 같은 구·동·지번·단지명·면적대로 정의했다.",
                 "최근 30일 비교 후보는 사후 다운로드에서 확인한 발생 이력이며 계약 당시 공개 여부를 복원하지 못한다.",
                 "같은 공개 조건은 구·동·단지명·지번·계약일·면적·층·금액 일치이다. 같은 호 또는 중복 신고 여부는 미검증이다.",
                 "해제는 원자료 공개 해제일 기준이다. 실제 사유·기망·당사자·행정정정은 미검증이다."]}
    (HERE/"review_validation.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),
                                                encoding="utf-8")
    public_fields = (
        "checked", "verified_source_fields_per_row", "verified_top50_ranking",
        "actual_gt_interval_upper_rows", "direct_rows", "public_cancelled_as_of_snapshot",
        "cancelled_by_day60", "cancelled_later_than60", "missing_comparable_6m",
        "missing_6m_but_has_last_30d_in_hindsight", "distinct_complex_identities",
        "complexes_with_two_or_more_flags", "rows_at_these_complexes",
        "substantive_human_judgment",
    )
    public_summary = {key: rows[key] for key in public_fields}
    public_summary["rank_groups"] = rank_group_summary(reviewed)
    (ROOT/"analysis/review50_summary.json").write_text(
        json.dumps(public_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in rows.items() if k not in
          {"input_file_sha256","verified_original_workbooks","notes","highest_repetition"}},ensure_ascii=False))


if __name__ == "__main__":
    main()
