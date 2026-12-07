"""Retrieve the public Seoul transaction-information XLS for each district and year."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
PAGE = "https://land.seoul.go.kr/land/rtms/transactionInfo.do"
EXPORT = "https://land.seoul.go.kr/land/rtms/getRtmsTransactionList.do"
DISTRICTS = {
    "11110": "종로구", "11140": "중구", "11170": "용산구", "11200": "성동구",
    "11215": "광진구", "11230": "동대문구", "11260": "중랑구", "11290": "성북구",
    "11305": "강북구", "11320": "도봉구", "11350": "노원구", "11380": "은평구",
    "11410": "서대문구", "11440": "마포구", "11470": "양천구", "11500": "강서구",
    "11530": "구로구", "11545": "금천구", "11560": "영등포구", "11590": "동작구",
    "11620": "관악구", "11650": "서초구", "11680": "강남구", "11710": "송파구",
    "11740": "강동구",
}


def fetch(year, code):
    start = f"{year}0101"
    end = f"{year}0930" if year == 2026 else f"{year}1231"
    params = {"sggCd": code, "bjdong10Cd": "", "selectGubun": "1", "rnCd": "",
              "startDate": start, "endDate": end, "bldgGbn": "AP", "rightGbnGrp": "RTMS"}
    url = f"{EXPORT}?{urllib.parse.urlencode(params)}"
    path = RAW / f"{year}_{code}.xls"
    receipt = path.with_suffix(".json")
    if path.exists() and receipt.exists():
        meta = json.loads(receipt.read_text("utf-8"))
        if hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]:
            return meta
        raise ValueError(f"Existing snapshot hash mismatch: {path}")
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"Referer": PAGE})
            with urllib.request.urlopen(request, timeout=90) as response:
                buf = response.read()
                server_date = response.headers.get("Date")
            if not buf.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
                raise ValueError("Expected an XLS workbook")
            digest = hashlib.sha256(buf).hexdigest()
            meta = dict(file=path.name, gu=DISTRICTS[code], sgg_code=code, start=start, end=end,
                        url=url, source_page=PAGE, sha256=digest, size_bytes=len(buf),
                        retrieved_utc=datetime.now(timezone.utc).isoformat(), http_date=server_date)
            staging = path.with_suffix(".part")
            staging.write_bytes(buf)
            staging.replace(path)
            receipt.write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
            return meta
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(exist_ok=True)
    jobs = [(2024, "11680")] if args.pilot else [(yr, cd) for yr in range(2020, 2027) for cd in DISTRICTS]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = {executor.submit(fetch, yr, cd): (yr, cd) for yr, cd in jobs}
        for i, task in enumerate(concurrent.futures.as_completed(tasks), 1):
            results.append(task.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} files", flush=True)
    if not args.pilot:
        (ROOT / "raw_manifest.json").write_text(json.dumps(sorted(results, key=lambda x: x["file"]),
                ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    main()
