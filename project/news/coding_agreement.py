"""Check independent human and model annotations on the fixed 200-article sample."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE=Path(__file__).resolve().parent
LABELS=["상승","하락","중립","혼합"]


def agreement(frame, a, b):
    completed=frame[a].ne("") & frame[b].ne("")
    n=int(completed.sum())
    if n!=200:
        return {"paired_n":n,"kappa":None,"status":"UNVERIFIED"}
    value=float(cohen_kappa_score(frame.loc[completed,a],frame.loc[completed,b],labels=LABELS))
    if pd.isna(value):
        return {"paired_n":n,"kappa":None,"status":"UNDEFINED_NO_VARIATION"}
    return {"paired_n":n,"kappa":value,"agreement_rate":float(frame[a].eq(frame[b]).mean()),
            "status":"MEETS_THRESHOLD" if value>=.6 else "BELOW_THRESHOLD"}


def main(path, llm_path):
    source=pd.read_csv(HERE/"coding_200.csv",dtype=str,keep_default_na=False)
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    if len(df)!=200 or not df.article_id.is_unique or set(df.article_id)!=set(source.article_id):
        raise ValueError("Use exactly the 200 original unique article IDs.")
    lm=pd.read_csv(llm_path,dtype=str,keep_default_na=False)
    if list(lm.columns)!=["article_id","llm_label"] or len(lm)!=200 or not lm.article_id.is_unique:
        raise ValueError("Model label manifest must contain exactly 200 unique ID-label pairs.")
    if set(lm.article_id)!=set(source.article_id) or not lm.llm_label.isin(LABELS).all():
        raise ValueError("Model IDs or labels do not match the fixed rubric and sample.")
    mapped=df.article_id.map(lm.set_index("article_id").llm_label)
    if "llm_label" in df and (df.llm_label.ne("")&df.llm_label.ne(mapped)).any():
        raise ValueError("A supplied model label disagrees with the independent manifest.")
    df["llm_label"]=mapped
    for column in ("human_a","human_b","llm_label"):
        df[column]=df[column].str.strip()
        if not df[column].isin(["",*LABELS]).all():
            raise ValueError(f"Allowed labels in {column}: {LABELS}")
    result={f"{a}_vs_{b}":agreement(df,a,b) for a,b in
            (("human_a","human_b"),("human_a","llm_label"),("human_b","llm_label"))}
    print(json.dumps({"llm_labels_n":int(df.llm_label.ne("").sum()),"comparisons":result},
                     ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("coded_file",type=Path,nargs="?",default=HERE/"coding_200.csv")
    parser.add_argument("--llm-labels",type=Path,default=HERE/"llm_labels_200.csv")
    args=parser.parse_args()
    main(args.coded_file,args.llm_labels)
