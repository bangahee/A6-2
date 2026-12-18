# 데이터 누수(Data Leakage) 방지 근거 — 트랙 B 시계열

시계열 예측에서 누수란 **예측 시점에는 알 수 없었던 미래 정보가 학습이나 전처리에 섞이는 것**입니다. 누수가 있으면 Validation/Test 성능이 실제보다 좋게 나오고, 실제 운영에서는 그 성능이 재현되지 않습니다. 이 프로젝트는 미션의 체크포인트 4가지를 모두 코드로 구현했고, **단위 테스트로 자동 검증**합니다.

```bash
python -m unittest discover tests -v     # tests/test_leakage.py: 6개 테스트 모두 통과
```

## 데이터와 분할

| 구간 | 기간 | 일수 | 종가 범위 (USD) |
|---|---|---|---|
| Train | 2015-01-05 ~ 2022-09-09 | 1,935 | 20.53 ~ 177.65 |
| Validation | 2022-09-12 ~ 2023-10-17 | 277 | — |
| Test | 2023-10-18 ~ 2025-12-31 | 553 | 163.10 ~ 285.20 |

AAPL 일봉(yfinance, 배당·분할 조정 종가) 2,766일 → 첫 행(수익률 계산 불가) 제거 후 2,765일. 출처: [`data/AAPL_2015-01-01_2025-12-31.csv`](../data/AAPL_2015-01-01_2025-12-31.csv), 로그: [`baselines_log.txt`](baselines_log.txt).

## 체크포인트별 근거

| No | 체크 항목 | 구현 위치 | 어떻게 지켰는가 | 검증 테스트 |
|---|---|---|---|---|
| 1 | 시간순 분할 | `timeseries/data.py` `chronological_split()` | 날짜 오름차순 그대로 앞 70% / 다음 10% / 마지막 20%로 자릅니다. `shuffle`이나 무작위 분할(`train_test_split`)을 쓰지 않습니다. | `test_1_chronological_split`: Train 마지막 날 < Validation 첫날 < … |
| 2 | 전처리 Fit 구간 제한 | `fit_scaler(values, train_end)` | 표준화 평균·표준편차를 `values[:train_end]`(Train 행)만으로 계산하고, Validation/Test에는 같은 통계로 `transform()`만 적용합니다. 타깃(종가·수익률) scaler도 똑같이 Train에서만 fit합니다. | `test_2_scaler_fit_on_train_only`: Test 값을 10배로 바꿔도 scaler 통계가 변하지 않음 |
| 3 | 윈도우 생성 규칙 | `make_windows()` | 타깃 시점 t의 입력은 `features[t-window : t]`, 즉 **t-window ~ t-1일**입니다. 파이썬 슬라이스 끝은 포함되지 않으므로 t일 값은 입력에 들어가지 않습니다. 함수 안의 `assert`도 이를 확인합니다. | `test_3_no_lookahead_in_windows`: 값=시점 번호인 배열로 입력 마지막 값이 정확히 t-1임을 확인 |
| 4 | 피쳐 생성 시점 | `make_features()` | 피쳐는 **분할 전에** 전체 시계열에 대해 한 번 만들지만, t행의 피쳐는 t일과 t-1일 값만 사용합니다(`shift(1)`은 과거 방향). 따라서 분할 전에 만들어도 미래 정보가 섞이지 않습니다. 오히려 분할 후에 만들면 Validation/Test 첫 행들의 지연값이 사라져 구간마다 손실이 생깁니다. | `test_4_features_use_only_past`: 1,001번째 날 이후 가격을 3배로 조작해도 그 전 피쳐는 완전히 동일 |

### 4번을 조금 더 자세히: "분할 전에 만들어도 되는 피쳐"의 조건

| 피쳐 | 정의 | t행이 참조하는 날 | 분할 전에 생성해도 되는가 |
|---|---|---|---|
| `ret` (로그 수익률) | log(Close_t / Close_{t-1}) | t, t-1 | ✅ 과거만 참조 |
| `vol_chg` (거래량 변화) | log(Volume_t / Volume_{t-1}) | t, t-1 | ✅ |
| `hl` (일중 변동폭) | (High_t − Low_t) / Close_t | t | ✅ |
| (예시) 중앙 이동평균 | `rolling(5, center=True)` | t-2 ~ **t+2** | ❌ 미래 참조 — 사용하지 않음 |
| (예시) 전체 기간 정규화 | (x − 전체 평균) / 전체 표준편차 | **모든 날** | ❌ Test 통계 사용 — 대신 2번 방식 사용 |

t행의 피쳐에는 t일 장 마감 값이 들어가므로, **t일을 예측할 때는 t-1행까지만 입력으로 씁니다**(3번 규칙). 결국 "t일 종가를 예측하는 데 사용한 모든 정보는 t-1일 장 마감까지 공개된 정보"입니다.

## 그 밖에 누수가 생길 수 있었던 지점과 대응

| 지점 | 위험 | 대응 |
|---|---|---|
| 모델 선택 | Test 성능을 보고 모델·하이퍼파라미터를 고르면 Test가 사실상 학습에 쓰임 | SMA 창 크기, EMA α, 최종 딥러닝 모델, Random Search 최적 설정을 모두 **Validation MAE로** 선택 (`run_baselines.py`, `compare_timeseries.py`, `bonus_hparam_search.py`) |
| Early Stopping | Test Loss로 멈추면 누수 | Validation Loss로만 판단 |
| 베이스라인 | SMA/EMA가 t일 값을 포함하면 누수 | SMA는 y(t-1)~y(t-n), EMA는 y(t-1)과 ŷ(t-1)만 사용. 선형 회귀 계수는 Train 구간에서만 추정 (`test_baselines_use_only_past`) |
| 수익률 → 가격 복원 | 복원에 t일 값을 쓰면 누수 | ŷ(t) = **y(t-1)**·exp(r̂(t)). Naive와 같은 정보만 사용 |
| 구간 경계의 윈도우 | Validation/Test 첫 윈도우는 직전 구간의 날을 입력으로 씀 | 입력이 **과거** 구간이므로 누수가 아닙니다(실제 운영에서도 어제까지의 데이터를 씀). 타깃 날짜는 모두 해당 구간 안에 있음 (`test_prepare_shapes`) |
| 미니배치 셔플 | Train 윈도우 순서를 섞음 | 셔플은 Train 구간 **내부**에서만 일어나며, 각 윈도우 안의 시간 순서는 그대로이므로 누수와 무관 |
| 데이터 증강 | 금융 시계열에 Jittering/Time-warping 적용 시 수익률 분포·자기상관 훼손 | 시계열 증강은 사용하지 않음 (미션 주의 사항 준수) |

## 누수를 막은 대가: 분포 이동(Distribution Shift)

Train 종가는 최대 177.65달러인데 Test 종가는 163~285달러입니다. Train 통계로만 표준화하면 Test 가격은 Train에서 본 적 없는 범위(표준화 값 약 +2 ~ +4)가 됩니다. 전체 기간으로 정규화했다면 이 문제가 가려졌겠지만, 그것은 **미래의 가격 범위를 미리 알려 주는 누수**입니다. 이 프로젝트는 누수를 허용하는 대신 **예측 대상을 가격 수준에서 수익률로 바꾸어** 문제를 해결했습니다. 자세한 내용은 [`DIAGNOSIS_REPORT.md`](DIAGNOSIS_REPORT.md)에 있습니다.
