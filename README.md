# 서울 아파트 실거래가 예측과 이상거래 후보 선별

**[인터랙티브 보고서 열기](https://junghyun9108.github.io/seoul-apartment-avm/)** · [오프라인용 HTML 다운로드](https://github.com/junghyun9108/seoul-apartment-avm/releases/download/report-v4/seoul-apartment-report-v4.html)

서울 아파트 매매 기록으로 계약 시점의 참고가격을 추정하고, 최근 비교 거래가 부족하거나 예측가격을 크게 벗어난 거래를 어떻게 해석할지 살펴본 대학원 팀프로젝트다. 공개 보고서에는 지역·기간별 집계와 연구 결과를 담았다. HTML을 내려받으면 인터넷 연결 없이 열람할 수 있다.

**최종 보고서** [PDF](docs/downloads/report.pdf) · [Word](docs/downloads/report.docx) · **발표 자료** [PPTX](docs/downloads/slides.pptx) · [PDF](docs/downloads/slides.pdf)

최종 보고서와 발표 자료는 최종 모델인 LightGBM 기준이다. 인터랙티브 HTML 보고서는 이전 최종 모델인 랜덤포레스트 기준이라 일부 수치가 다르다([변경 내역](MODEL_UPDATE.md)).

## 뉴스·시계열 예측과 거래별 설명 (12월 10일 보완)

| 분석 | 확인한 결과 |
|---|---|
| 전월 뉴스 | 81개월 기사 제목 3,452건에서 주제 비중과 상승·하락 표현을 집계했다. 2026년 미해제 거래 51,249건에서 기사 수·주제를 더하면 MAPE가 8.655%에서 8.701%로 높아졌다. 방향 표현까지 더한 별도 실험은 8.555%였지만 2022년 하반기에는 여섯 달 모두 악화됐다. [뉴스 수집·분석](project/news/) · [세 기간 비교](project/forecast/avm_lexicon_sensitivity.csv) |
| 월별 시세 예측 | 25개 구의 ㎡당 중위 거래가를 월초에 예측했다. 2026년 구·월 225개의 MAPE는 SARIMA 6.56%, 최근 관측값 유지 6.57%였다. 2025년에는 최근 관측값 유지가 더 정확했다. [예측과 금리 시차 분석](project/forecast/) |
| 거래별 SHAP | 2025년 검증과 2026년 평가 거래 134,984건의 상위 변수 다섯 개와 부호를 기록했다. HTML에서 거래 번호로 조회할 수 있다. 이 파일은 랜덤포레스트 기준이며, 최종 LightGBM의 거래별 기여도는 [별도 파일](project/models/results/contribution_summary.csv)에 있다. [거래별 설명](project/explanations/) |

가격 방향 표현은 사전으로 집계했다. 언어모델은 고정 표본 [200건을 별도로 판독](project/news/llm_labels_200.csv)했다. 팀원 두 사람의 독립 코딩과 일치도(κ)는 미검증이며 [200건 코딩표](project/news/coding_200.csv)에 원문 링크가 있다. 세 실험은 LightGBM 전환([변경 내역](MODEL_UPDATE.md)) 전에 수행해 당시 최종 랜덤포레스트의 선정과 예측값을 유지했다.

## RQ1·RQ2 검정 보완 (12월 11일)

| 분석 | 확인한 결과 |
|---|---|
| RQ1 가정과 구별 차이 | 로그 ㎡당가는 정규에 가깝고(왜도 0.3~0.4) 표준편차 비는 1.01이다. 통제 전 17.0% 차이가 통제 후 9.2%로 줄었다. 24개 구 중 19개 구에서 할증이 양수이고 8개 구는 유의했으며, 구 사이 이질성이 크다(I² 65%). [가정 점검·거리 구간·자치구별 할증](project/inference_checks/) |
| RQ2 기획안 판정 | 최종 LightGBM 예측가 기준으로 해제(−1.0%p)와 직거래(−9.6%p) 모두 가설과 반대 방향이라 기각했다. 직거래의 29.2%가 적정가보다 20% 이상 낮게 체결됐다(중개거래 1.9%). 잔차율 상위 5%의 해제율은 2.98%로 나머지 2.22%보다 높지만(p = 0.008), 해제율이 가장 높은 구간은 가장 싸게 거래된 하위 10%다. [판정표와 분포](project/inference_checks/) |

## 연구 결과

2026년 12월 8일에 수집한 서울 25개 자치구의 **2020년 1월~2026년 9월 계약 자료 371,738건**을 분석했다. 이 건수는 계약일·수집일로 정의한 연구 표본이며 신고일 기준 공식 거래량과 집계 기준이 다르다.

| 질문 | 결과 | 근거 |
|---|---|---|
| 최근 시세 평균보다 예측이 정확한가? | 2025년 검증 MAPE로 선정한 LightGBM은 2026년 미해제 51,249건에서 MAPE 7.98%를 기록했다([모델 변경](MODEL_UPDATE.md)). 단지·면적대의 최근 6개월 평균을 우선 사용하는 기준모델은 12.01%였다. | [모델 비교표](project/models/results/comparison.csv) · [검증 단계 선정 근거](project/models/results/selection.json) |
| 과대평가도 줄었는가? | 원자료에서 10% 경계를 검산한 결과, 실거래가보다 **10%를 초과해** 높게 예측한 건수는 기준모델 5,933건(11.58%)에서 LightGBM 5,435건(10.61%)으로 줄었다. 이전 최종 모델인 랜덤포레스트는 7,318건(14.28%)으로 늘었었다. | [경계값 검산](project/analysis/overvaluation_threshold.json) · [지역·세그먼트 성능](project/models/results/segments.csv) |
| 역세권과 가격은 어떤 관계인가? | 좌표 등 분석 조건을 충족한 178,391건에서 자치구·계약분기·면적·층·연식을 통제한 결과, 역 500m 이내 거래의 ㎡당 가격이 9.20% 높았다. 단지 군집 강건 95% 신뢰구간은 6.00~12.50%다. | [회귀 결과](project/analysis/rq1.json) · [거리 기준 민감도](project/geo/sensitivity.csv) |
| 고가 후보에서 계약 해제가 얼마나 보이는가? | 60일 관찰이 가능한 52,988건의 해제율은 2.26%, 예측가 대비 고가 상위 5%의 해제율은 2.98%였다. 계약 해제는 거래의 이상 여부를 직접 판정할 수 없는 대리 지표다. | [해제율과 집단 비교](project/analysis/rq2.json) · [상위 50건 원천 대조 집계](project/analysis/review50_summary.json) |

단위는 거래금액 만원, 전용면적 ㎡, 단위면적 가격 만원/㎡다. MAPE는 각 건의 절대 백분율 오차를 거래 수 기준으로 평균한 값이다. 지역별 수치는 해당 지역의 평가 표본에 한정된다. [지역별 예측구간 포함률](project/models/results/intervals.csv) · [단지 규모별 오차](project/analysis/extra_segments.csv)

**10% 경계의 해석.** 기준모델의 과대예측 건수는 원래 부동소수점 비교표에서 5,943건, 유효숫자 10자리로 내보낸 ㎡당 예측표를 쓴 기존 과제 보고서에서 5,939건이었다. 비율 1.10에서 0.0000001 이내인 11건의 비교 거래를 다시 찾아 원자료 가격과 면적을 분수로 계산하면 11건 모두 정확히 10%다. 이 동률을 엄격한 초과에서 제외한 값은 5,933건이다. 최종 LightGBM에는 이 경계 범위에 든 거래가 없다. 어느 집계에서도 최종 모델의 과대예측 건수가 더 적다. [검산 코드](project/models/check_overvaluation.py)

±10% 적중은 양끝의 동률을 포함한다. 기준모델의 2026년 적중은 33,955/51,249건(66.25%)이었다. 2025년 수집일 현재 미해제 표본 75,777건에서 적중 55,682건, 과대예측 7,636건이었다. 모델 선정 당시 사용할 수 있던 71,590건에서는 각각 52,767건과 7,162건이었다. 세 모집단의 반올림 전·후 값과 경계 건수를 한 파일에 수록했다. [비교표와 경계 검산](project/analysis/overvaluation_threshold.json)

## 자료와 재현

실거래 자료를 계약일 기준으로 학습(2020~2024년), 검증(2025년), 최종 평가(2026년 1~9월)에 배정했다. 과거 거래는 계약 후 31일째부터 모델이 사용할 수 있다고 가정했다. 개별 신고·공개 이력과 실제 은행 감정 의뢰 내역은 확인하지 못했다.

### 거래별 데이터 다운로드

| 파일 | 행 수 | 내용 |
|---|---:|---|
| [trades.csv.gz](project/trades/trades.csv.gz) | 371,738 | 계약일, 단지명, 지번, 면적, 층, 실거래금액, 해제일을 담은 거래 자료 |
| [trade_geo.csv.gz](project/geo/trade_geo.csv.gz) | 371,738 | 거래별 단지 좌표, 가까운 역과의 거리, 좌표 연결 결과. 좌표를 찾지 못한 거래도 포함 |
| [predictions.csv.gz](project/models/results/predictions.csv.gz) | 134,984 | 2025년 검증과 2026년 최종 평가 기간의 실거래가, 모델 예측값, 예측구간, 잔차율. 해제 거래도 포함 |

세 파일은 gzip으로 압축한 CSV다. 거래를 연결할 때는 실거래 파일의 `row_id`, 좌표 파일의 `trade_row_id`, 예측 파일의 `source_row_id`를 사용한다.

| 원천 | 수집 기준 |
|---|---|
| [서울부동산정보광장 아파트 매매](https://land.seoul.go.kr/land/rtms/transactionInfo.do) | 국토교통부 연계 자료를 자치구 25개, 계약연도 7개 구간으로 조회했다. [175개 원본의 요청 조건·수집 시각·SHA256](project/trades/raw_manifest.json) |
| [서울시 공동주택 아파트 정보](https://data.seoul.go.kr/dataList/OA-15818/S/1/datasetView.do) | 단지명·지번·사용승인연도로 연결한 현재 좌표와 세대수를 사용했다. [매칭률](project/geo/district_coverage_eligible.csv) |
| [서울시 역사마스터](https://data.seoul.go.kr/dataList/OA-21232/S/1/datasetView.do) · [월별 역별 승하차](https://data.seoul.go.kr/dataList/OA-12251/S/1/datasetView.do) | 계약 전월 이용 실적이 확인된 역까지의 직선거리를 계산했다. 일부 노선의 이용 실적과 월초의 공표 시점은 복원하기 어렵다. [원천 해시와 점검 결과](project/geo/quality.json) |
| [한국은행 기준금리 변동 추이](https://www.bok.or.kr/portal/singl/baseRate/list.do?dataSeCd=01&menuNo=200643) | 계약 전월 말 기준금리를 결합했다. [변환값](project/macro/lagged.csv) · [원천 정보](project/macro/source.json) |

**공개 결과 검산.** 저장소 최상위에서 Python으로 실행한다. 표준 라이브러리만 사용해 두 평가기간의 자치구별 건수·가중 성능, 해제율, 과대평가 건수 및 좌표 매칭 건수를 확인한다.

```shell
python project/verify_results.py
```

공개 집계를 이용해 공유 보고서를 다시 생성할 수 있다.

```shell
python report/build_report.py --project project --output docs/index.html
```

**원천부터 다시 분석.** 검증 환경은 Python 3.14다. 재수집하면 공식 원천의 사후 정정과 해제 반영으로 숫자가 달라질 수 있다. 새 복제본에서 실행하고 첫 수집 시점의 파일 해시와 비교하면 차이를 추적할 수 있다. 최초 다운로드에는 인터넷 연결이 필요하다.

```shell
python -m pip install -r project/requirements.txt
python project/trades/download.py --pilot
python project/trades/download.py
python project/trades/prepare.py
python project/geo/fetch.py
python project/geo/prepare.py
python project/macro/extract.py
python project/models/run.py project/trades/trades.csv.gz --macro project/macro/lagged.csv --geo project/geo/trade_geo.csv.gz
python project/models/audit.py project/trades/trades.csv.gz
python project/inference.py eda rq1 rq2 cases subgroup
python project/geo/sensitivity.py
python project/geo/review_validation.py
python project/models/check_overvaluation.py
python project/diagnostics/run.py
python project/models/cost_scenario.py
python project/verify_results.py
```

상위 50건의 원천 필드를 대조한 결과와 감정 의뢰 비용 시나리오는 용도가 다르다. 전자는 전산 대조이며 거래 사유에 대한 현장 판독은 미검증이다. 후자는 의뢰비·대출비율·부도확률·감정 효과를 가정한 연구용 계산이다. [비용 가정과 민감도](project/models/results/cost_scenario.json)
