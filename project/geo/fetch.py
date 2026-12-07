"""Fetch the three public input tables via Seoul Open Data's CSV download button."""
import csv
import hashlib
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


RAW = Path(__file__).resolve().parent / "raw"
DOWNLOAD = "https://datafile.seoul.go.kr/bigfile/iot/sheet/csv/download.do"
SOURCES = [
    ("complexes.csv", "OA-15818", "k-아파트코드"),
    ("station_master.csv", "OA-21232", "역사_ID"),
    ("monthly_ridership.csv", "OA-12251", "사용월"),
]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, dataset, first_column in SOURCES:
        dest = RAW / name
        if dest.exists():
            print(f"Using retained snapshot {dest.name}")
            continue
        params = {"srvType":"S","infId":dataset,"serviceKind":"0","pageNo":"1","ssUserId":"SAMPLE_VIEW"}
        if dataset == "OA-15818":
            params["strOrderby"] = "SN ASC"
        req = Request(DOWNLOAD, data=urlencode(params).encode(), headers={
            "Content-Type":"application/x-www-form-urlencoded",
            "Referer":f"https://data.seoul.go.kr/dataList/{dataset}/S/1/datasetView.do",
        })
        with urlopen(req, timeout=120) as response:
            body = response.read()
        header = body.splitlines()[0].decode("cp949")
        if first_column not in next(csv.reader([header])):
            raise ValueError(f"Unexpected CSV schema for {dataset}")
        temp = dest.with_suffix(".incomplete")
        temp.write_bytes(body)
        temp.replace(dest)
        print(dest.name, hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    main()
