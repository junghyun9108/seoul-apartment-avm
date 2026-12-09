"""Prepare the tables and interpretation shared by HTML, PDF and the slide deck."""
import csv
import gzip
import json
from pathlib import Path
from extension import LABELS

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "project"
STAGES = {"stress_2022H2":"2022년 하반기", "validation_2025":"2025년 검증", "test_2026":"2026년 1~9월"}


def rows(path):
    with (PROJECT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(head, values):
    return dict(kind="table",head=head,rows=values)


def note(title, text):
    return dict(kind="paragraph",title=title,text=text)


def section(title, lead, items, slide_title, slide_lead, caption):
    return dict(title=title, lead=lead, items=items, slide_title=slide_title, slide_lead=slide_lead,
                caption=caption, slide_note=" ".join(i["text"] for i in items if i["kind"]=="paragraph"))


def build():
    news = json.loads((PROJECT/"news/results.json").read_text(encoding="utf-8"))
    counts = rows("news/monthly.csv")
    topic_labels = ["건축과 도시", "단지와 경매", "강남·분양과 가격 방향", "주택 가격과 전세"]
    news_table = table(["주제", "학습 때 비중이 높았던 단어"],
                       [[label," · ".join(topic["words"][:4])] for label,topic in zip(topic_labels,news["topics"].values(),strict=True)])
    n_art = news["predictor_articles"]
    labels = rows("news/llm_labels_200.csv")
    label_n = {key:sum(r["llm_label"]==key for r in labels) for key in ("상승","하락","혼합","중립")}
    assert len(labels)==sum(label_n.values())==200
    news_section = section("서울 아파트가 언론 제목에 등장한 방식",
        f"2019년 12월~2026년 8월에 발행된 제목 {n_art:,}건을 다음 달 거래와 연결했다.",[
        news_table,
        note("표본",f"Google 뉴스 한국어 RSS에서 발행월을 지정해 검색하고, 제목에 ‘서울’과 ‘아파트’가 모두 있는 기사만 남겼다. 발행월과 중복을 확인했다. 거래에 연결한 기간은 {len(counts)}개월, 한 달 표본은 {news['min_month_articles']}~{news['max_month_articles']}건이다."),
        note("토픽과 가격 방향",f"거래 표본보다 앞선 2018년 1월~2019년 11월 제목 {news['pretrain_n']}건으로 Kiwi 형태소 분석과 LDA를 학습했다. 어휘와 주제를 고정한 뒤 월별 주제 비중을 구했다. 사전 어휘가 없는 제목 {news['zero_known_tokens_predictor']}건은 주제 평균에서만 제외했다. 상승·하락 표현은 별도 사전으로 집계했다."),
        note("제목 200건의 별도 판독",f"언어모델이 고정 표본을 읽은 결과는 상승 {label_n['상승']}건, 하락 {label_n['하락']}건, 혼합 {label_n['혼합']}건, 중립·판단 불가 {label_n['중립']}건이었다. 팀원 두 명의 독립 판독이 남아 일치도(κ)는 계산할 수 없다. 이 라벨은 거래가격 예측에 사용하지 않았다."),
        note("표본의 한계",f"검색 시점에 복원한 표본이다. 예비 학습까지 포함한 월별 검색 {news['query_months']}회 중 {news['at_100_months']}회가 응답 한도 100건에 닿았다. 당시 독자가 실제 본 기사 목록과 시장 전체의 보도량은 확인할 수 없다.")],
        "서울 아파트 뉴스 제목에 나타난 네 주제",
        f"기사 {n_art:,}건의 제목을 81개월로 묶어 한 달 뒤 거래와 연결했다.",
        "제목에 쓰인 상승·하락 표현을 집계했다. 뉴스의 방향과 실제 집값의 움직임은 별개다.")
    scores = {(r["stage"],r["model"]):r for r in rows("forecast/forecast_scores.csv")}
    forecasts = table(["관측 기간","구·월 수","최근값 유지 MAPE","SARIMA MAPE"],
        [[label,scores[stage,"sarima"]["district_months"],f'{float(scores[stage,"naive"]["mape_pct"]):.2f}%',
          f'{float(scores[stage,"sarima"]["mape_pct"]):.2f}%'] for stage,label in STAGES.items()])
    cor = [r for r in rows("forecast/rate_correlations.csv") if r["gu"]=="서울 전체" and r["rate"]=="mortgage" and r["period"]=="full_descriptive"]
    cor_text = ", ".join(f'{r["lag"]}개월 {float(r["pearson_logprice_change_rate_change"]):+.2f}' for r in cor)
    forecast_section = section("자치구의 월별 가격을 얼마나 예측할 수 있나",
        "매월 초 25개 자치구에서 그달 거래될 아파트의 ㎡당 중위가격을 예측했다.",[
        forecasts,
        note("예측 방법","계약 후 30일의 신고 지연을 가정하고 월 전체 거래를 볼 수 있는 시점까지만 학습했다. 계절 주기 12개월의 SARIMA(0,1,0)(1,0,0)와 최근 관측값을 유지하는 방법을 같은 구·월에서 비교했다. 2022년 10월 종로구는 미해제 거래가 없어 평가에서 빠졌다."),
        note("오차의 의미","2026년 두 방법의 MAPE 차이는 0.02%p 미만이었다. 2025년과 2022년 하반기에는 최근값 유지의 오차가 작았다. 구별 거래 중위가격에는 그달 팔린 아파트의 면적·입지 구성 변화도 들어간다."),
        note("금리와 가격",f"한국은행의 신규취급 주택담보대출 금리 변동과 서울 로그 중위단가 변동의 시차 상관은 {cor_text}이었다. 공통 표본은 75개월이다. 거래가격 모형에는 계약월 초 이미 발표된 금리만 사용했다.")],
        "월 가격 예측에서 두 방법의 오차는 비슷했다",
        "2026년 25개 구의 225개 월별 관측에서 SARIMA와 최근값 유지의 차이는 0.02%p 미만이었다.",
        "표본은 거래 건수가 아닌 자치구·월이다. 2025년과 2022년 하반기에는 최근값 유지의 오차가 작았다.")
    avm = {(r["stage"],r["features"]):r for r in rows("forecast/avm_scores.csv")}
    paired = {(r["stage"],r["before"],r["after"]):r for r in rows("forecast/avm_paired.csv")}
    comparison = table(["평가 기간", "동일 거래 수", "금리까지", "+ 월 가격 예측", "+ 전월 뉴스"],[
        [label, f'{int(avm[stage,"rates"]["n"]):,}', *[f'{float(avm[stage,s]["mape_pct"]):.3f}%' for s in ("rates","sarima","news")]]
        for stage,label in STAGES.items()])
    news_gain = float(paired["test_2026","sarima","news"]["mape_reduction_pp"])
    direction = "줄었다" if news_gain>0 else "늘었다"
    test_pair = paired["test_2026","sarima","news"]
    lex = {r["stage"]:r for r in rows("forecast/avm_lexicon_sensitivity.csv")}
    sensitivity = ("기사 제목의 상승·하락 표현 점수를 한 열 더 넣었을 때의 MAPE는 "
                   + ", ".join(f'{label} {float(lex[stage]["news_plus_lex_mape_pct"]):.3f}%' for stage,label in STAGES.items())
                   + "였다. 2026년에는 더 낮았지만 2022년 하반기에는 여섯 달 모두 높아졌다. 표현 사전에 따른 탐색 결과이며 사람의 감성 판정과 일치하는지는 확인하지 못했다.")
    feature_section = section("월 시세와 뉴스를 더한 거래가격 예측",
        f"2026년 같은 거래에 전월 뉴스를 추가했을 때 평균 절대백분율오차는 {abs(news_gain):.3f}%p {direction}.",[
        comparison, note("비교 조건","각 평가기간 시작 전에 확보 가능한 거래로 15잎 부스팅을 새로 학습했다. 각 행의 세 모형은 학습·평가 거래와 설정이 같다. 거래 이력·단지 군집·금리에 자치구 월 가격 예측을 더하고, 마지막으로 전월 기사 수와 주제 비중을 추가했다."),
        note("월 단위 점검",f"뉴스 추가 후 2026년 {test_pair['months']}개월 중 {test_pair['positive_months']}개월에서 오차가 줄었다. 거래들이 같은 달 뉴스를 공유하므로 월을 묶어 비교했다(부호 무작위화 p={float(test_pair['signflip_p_month']):.3f})."),
        note("상승·하락 표현을 더한 경우",sensitivity),
        note("기존 최종 모델과의 관계","앞서 선정한 랜덤포레스트의 8.61%는 기존 평가 결과다. 이 표는 새 변수를 한 묶음씩 더한 별도 실험이며, 결과를 보고 최종 모델을 다시 선정하지 않았다.")],
        "월 가격·뉴스 변수를 더한 거래가격 예측",
        f"2026년 미해제 거래 51,249건에서 뉴스 추가 후 MAPE가 {abs(news_gain):.3f}%p {direction}.",
        "상승·하락 표현을 따로 더하면 2026년 MAPE는 8.555%로 낮아졌지만 2022년 하반기에는 여섯 달 모두 악화됐다.")
    audit = json.loads((PROJECT/"explanations/explanation_audit.json").read_text(encoding="utf-8"))
    with gzip.open(PROJECT/"explanations/trade_shap_top5.csv.gz","rt",encoding="utf-8-sig") as f:
        case = next(r for r in csv.DictReader(f) if r["split"]=="test")
    with gzip.open(PROJECT/"models/results/predictions.csv.gz","rt",encoding="utf-8-sig") as f:
        pred = next(r for r in csv.DictReader(f) if r["row_id"]==case["row_id"])
    case_table = table(["해당 거래의 상위 변수","로그 단가 기여도"],
        [[LABELS[case[f"feature_{i}"]],f'{float(case[f"shap_{i}"]):+.4f}'] for i in range(1,6)])
    case_title = f'{pred["date"][:10]} {pred["gu"]} {pred["name"]}'
    case_lead = f'{case_title} 거래의 예측가는 {float(pred["pred_amount"])/10000:.2f}억원, 실거래가는 {float(pred["amount"])/10000:.2f}억원이었다.'
    shap_section = section("거래별 SHAP으로 읽는 예측가격",case_lead,[
        case_table, note("사례 선정",f'2026년 평가 파일의 첫 거래(번호 {pred["row_id"]}, 원천 {pred["source_row_id"]})다. 기여도의 절댓값이 큰 순서로 정렬했다. 양수는 기준보다 예측 단가를 높인 요인이고 음수는 낮춘 요인이다.'),
        note("한 거래에서 합이 맞는지",f'기준 로그 단가 {float(case["base_log_ppm"]):.4f}에 다섯 변수와 나머지 열 개의 합({float(case["other_shap_sum"]):+.4f})을 더하면 {float(case["pred_log_ppm"]):.4f}다. 지수로 변환한 ㎡당 가격에 면적을 곱하면 예측 총액이 된다.'),
        note("전체 거래 설명",f'검증·평가의 해제 거래를 포함해 {audit["output_rows"]:,}건을 계산했다. 각 시기의 랜덤포레스트와 학습 거래 32건을 비교 기준으로 사용했다. 이는 정해진 참조 표본에 대한 모델 설명이다. 두 변수가 함께 움직일 때의 인과효과나 감정가를 뜻하지 않는다.')],
        "SHAP으로 본 거래가격 예측의 다섯 요인",case_lead,
        f'거래 {pred["row_id"]} · 기여도의 단위는 로그(만원/㎡)다. HTML에서 다른 거래 번호도 조회할 수 있다.')
    return [news_section,forecast_section,feature_section,shap_section]


if __name__=="__main__":
    (HERE/"extension_content.json").write_text(json.dumps(build(),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
