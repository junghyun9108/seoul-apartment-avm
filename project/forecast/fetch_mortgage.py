"""Download monthly mortgage rates from ECOS and their BOK public calendar dates."""
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
CALENDAR = "https://www.bok.or.kr/portal/stats/statsPublictSchdul/listCldr.do"
ECOS = "https://ecos.bok.or.kr/api/StatisticSearch/sample/json/kr/1/10/121Y006/M"
MONTHS = pd.period_range("2019-06", "2026-09", freq="M")


def retrieve(url):
    with urlopen(url, timeout=30) as response:
        body = response.read()
    return body.decode("utf-8"), {"url": url, "sha256": hashlib.sha256(body).hexdigest()}


def calendar_month(p):
    url = f"{CALENDAR}?date={p}&menuNo=200775"
    text, source = retrieve(url)
    found = {}
    for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", text, re.S | re.I):
        day = re.match(r"\s*(\d{1,2})\b", unescape(re.sub(r"<[^>]+>", " ", cell)))
        if not day:
            continue
        for year, month in re.findall(r"(20\d{2})\s*년\s*(\d{1,2})\s*월\s*(?:중\s*)?금융기관\s*가중\s*평균\s*금리", cell):
            obs = pd.Period(f"{year}-{int(month):02}", "M")
            if obs < p:
                found[obs] = f"{p}-{int(day[1]):02}"
    return found, source


def main():
    values, calendar_dates, sources = {}, {}, []
    for i in range(0, len(MONTHS), 10):
        block = MONTHS[i:i+10]
        url = f"{ECOS}/{block[0].strftime('%Y%m')}/{block[-1].strftime('%Y%m')}/BECBLA0302"
        text, source = retrieve(url)
        for row in json.loads(text)["StatisticSearch"]["row"]:
            assert row["STAT_CODE"] == "121Y006" and row["ITEM_CODE1"] == "BECBLA0302"
            assert row["ITEM_NAME1"] == "주택담보대출"
            values[pd.Period(row["TIME"], freq="M")] = float(row["DATA_VALUE"])
        sources.append(source)
    if set(MONTHS) != set(values):
        raise ValueError("Incomplete ECOS coverage")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for found, source in pool.map(calendar_month, MONTHS + 1):
            for month, date in found.items():
                if month in calendar_dates and calendar_dates[month] != date:
                    raise ValueError(f"Ambiguous publication date for {month}")
                calendar_dates[month] = date
            sources.append(source)
    with (HERE / "mortgage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["month", "mortgage_rate_pct", "scheduled_release_date"])
        writer.writerows((str(m), values[m], calendar_dates.get(m, "")) for m in MONTHS)
    source_info = {"name": "한국은행 ECOS 예금은행 대출금리(신규취급액 기준) 주택담보대출",
                   "table": "121Y006", "item": "BECBLA0302", "unit": "연리%",
                   "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                   "missing_calendar": [str(m) for m in MONTHS if m not in calendar_dates],
                   "sources": sources}
    (HERE / "mortgage_source.json").write_text(json.dumps(source_info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"ECOS {len(values)} observations; {len(set(values) & set(calendar_dates))} calendar dates")


if __name__ == "__main__":
    main()
