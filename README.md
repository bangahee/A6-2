# AI가 어디서 자꾸 틀리는지 찾아내서 더 똑똑하게 만들기

데이터가 적은 **이미지 분류(트랙 A)** 와 **주가 시계열 예측(트랙 B)** 에서, 모델을 한 번 학습하고 끝내는 대신 **성능 병목을 진단하고 개선하는 사이클**을 수행한 프로젝트입니다.

두 트랙 모두 같은 4단계를 따릅니다.

1. **베이스라인 설정**: 딥러닝 전에 비교 기준을 먼저 측정합니다 (트랙 A: 사전학습 없는 모델 / 트랙 B: Naive·SMA·EMA·선형 회귀).
2. **딥러닝 모델 적용**: 트랙 A는 ResNet18 전이 학습, 트랙 B는 LSTM/GRU.
3. **편향/분산 진단과 오차 분석**: Train/Validation Loss 격차로 상태를 진단하고, 틀린 이미지를 사람이 직접 보고 원인을 태깅합니다.
4. **개선 적용과 성과 정량화**: 진단에 맞는 처방을 적용하고 전후 수치를 비교합니다.

## 결과 요약

| 항목 | 기준 | 결과 |
|---|---|---|
| Few-shot 전이 학습 (`train_transfer.py`) | 클래스당 50장 미만, Linear Probing vs Fine-tuning 비교 | ✅ 클래스당 40장. Linear Probing **77.30%**, 부분 미세 조정 **78.50%**, 전체 미세 조정 71.88% (Test) |
| 직접 학습 vs 사전학습 | 실험으로 비교 | ✅ 사전학습 없이 43.58% → 사전학습 78.50% (**+34.9%p**) |
| Layer Freezing 전략 (`experiment_freezing.py`) | 데이터 크기에 따른 최적 Fine-tuning 범위 | ✅ 클래스당 10·20장: Linear Probing 최고 / 40장: 부분 미세 조정 ≈ Linear Probing / 전체 미세 조정은 항상 최저 (시드 3개 평균) |
| 편향/분산 진단 (`reports/DIAGNOSIS_REPORT.md`) | Train/Validation Loss 곡선 + 진단 + 해결책 | ✅ 트랙 A: High Variance (격차 22~27%p) / 트랙 B: 분포 이동, Bayes 오차 |
| 오차 분석표 (`reports/error_analysis_table.csv`) | 오분류 30건 이상 태깅 + 통계 | ✅ 오분류 860장 중 무작위 60장 태깅. 1위 원인 **배경/잡음 41.7%**, 데이터 품질 23.3%, 모델 한계 20% |
| 시계열 베이스라인 (`run_baselines.py`) | 최소 2개, 딥러닝보다 먼저 측정 | ✅ 5종 9개 설정 (Naive, SMA×3, EMA×3, 선형 회귀×2) |
| 베이스라인 비교 (`reports/BASELINE_COMPARISON.md`) | MAE·RMSE·MAPE, 개선율(%) | ✅ GRU가 SMA(5) 대비 MAE **+40.9%**, EMA(0.5) 대비 **+20.1%**, Naive 대비 **−0.15%** (동급) |
| 시계열 개선 | 진단 → 개선 → 정량화 | ✅ 가격 직접 예측 → 수익률 예측: Test MAE 11.61 → 2.39 (**−79.4%**) |
| 누수 방지 (`reports/LEAKAGE_PREVENTION.md`) | 체크포인트 4개 근거 | ✅ 4개 모두 구현 + 단위 테스트 6개 통과 |
| 필수 시각화 4종 | Loss 곡선, 예측 vs 실제, 베이스라인 막대, 오분류 갤러리 | ✅ `ts_loss_*.png`·`tl_curves_*.png`, `ts_pred_vs_actual.png`, `ts_baseline_bar.png`, `error_gallery.png` |
| LSTM 구조 설명 (`reports/LSTM_ARCHITECTURE.md`) | 셀 상태, 게이트, 기울기 소실 완화, CNN vs RNN | ✅ 수식 + 직접 측정: 30일 전 기울기가 일반 RNN 3.5e-8 vs LSTM(Forget 편향 1) 4.8e-3 |
| 보너스 1: 하이퍼파라미터 탐색 | Random Search + 시각화 | ✅ 24회 Random Search, 영향도 1위 `layers` (\|ρ\|=0.65) |
| 보너스 2: Attention | LSTM + Attention | ✅ Test MAE 2.375 (Naive 2.383과 동급) |

## 설치 방법

Python 3.10 이상이 필요합니다. (개발 환경: Python 3.14, PyTorch 2.16, Apple M5 GPU(MPS))

```bash
git clone https://github.com/bangahee/A6-2.git
cd A6-2
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # torch, torchvision, yfinance, pandas, scikit-learn, matplotlib
```

GPU는 없어도 됩니다. `train_transfer.py`는 CUDA → MPS → CPU 순서로 자동 선택합니다. 트랙 B는 데이터가 작아 항상 CPU로 학습합니다.

## 실행 방법 (권장 순서)

```bash
# 0. 누수 방지 단위 테스트
python -m unittest discover tests -v

# ── 트랙 B: 시계열 ─────────────────────────────────────────────
# 1. 베이스라인을 먼저 측정 (딥러닝 학습 전)
python run_baselines.py

# 2. LSTM/GRU 학습
python train_timeseries.py --target price  --name lstm_price          # 개선 전: 가격 직접 예측
python train_timeseries.py --target return --name lstm_return         # 개선 후: 수익률 예측
python train_timeseries.py --target return --cell gru --name gru_return
python train_timeseries.py --target return --hidden 32 --dropout 0.3 --weight-decay 1e-4 --name lstm_return_reg
python train_timeseries.py --target return --attention --name lstm_attn_return    # 보너스 2

# 3. 비교표와 그래프
python compare_timeseries.py

# 4. 보너스 1: Random Search
python bonus_hparam_search.py

# 4-1. LSTM vs 일반 RNN 기울기 흐름 측정
python analyze_gradient_flow.py

# ── 트랙 A: 전이 학습 ─────────────────────────────────────────
# 5. 전략별 학습 (첫 실행 시 CIFAR-10 약 170 MB, ResNet18 가중치 약 45 MB 다운로드)
python train_transfer.py --strategy scratch
python train_transfer.py --strategy linear_probe
python train_transfer.py --strategy partial
python train_transfer.py --strategy full

# 6. 오분류 이미지 추출 → 태깅표 생성
python extract_errors.py --name partial
#    reports/error_analysis_table.csv의 '태그 카테고리'·'세부 원인' 열을 직접 채운 뒤
python make_error_gallery.py --name partial

# 7. 개선 실험 (High Variance 처방)
python train_transfer.py --strategy partial --aug color
python train_transfer.py --strategy partial --aug crop
python train_transfer.py --strategy partial --aug strong
python train_transfer.py --strategy partial --dropout 0.5 --weight-decay 1e-2 --name partial_reg

# 8. 데이터 크기 × Layer Freezing 전략 (27회 학습)
python experiment_freezing.py
```

노트북(Apple M5) 기준 대략적인 실행 시간은 트랙 B 학습이 모델당 5~20초, Random Search가 약 3분, 트랙 A 학습이 전략당 20~45초, `experiment_freezing.py`가 약 20분입니다.

### 실행 결과물 (생성되는 파일)

| 스크립트 | 생성 파일 |
|---|---|
| `run_baselines.py` | `reports/baselines_log.txt`, `reports/results/baselines.json` |
| `train_timeseries.py` | `figures/ts_loss_<name>.png`, `reports/ts_<name>_log.txt`, `reports/results/ts_<name>.json` |
| `compare_timeseries.py` | `figures/ts_baseline_bar.png`, `figures/ts_pred_vs_actual.png`, `reports/comparison_log.txt` |
| `bonus_hparam_search.py` | `figures/bonus_hparam_search.png`, `reports/bonus_hparam_search_log.txt` |
| `analyze_gradient_flow.py` | `figures/gradient_flow_rnn_lstm.png`, `reports/gradient_flow_log.txt` |
| `train_transfer.py` | `figures/tl_curves_<name>.png`, `reports/tl_<name>_log.txt`, `reports/results/tl_<name>.json` |
| `extract_errors.py` | `errors/<name>/*.png` (오분류 원본), `reports/error_analysis_table.csv`, `figures/error_contact_sheet.png`, `figures/tl_confusion_<name>.png` |
| `make_error_gallery.py` | `figures/error_gallery.png`, `figures/error_tag_stats.png`, `reports/error_analysis_stats.md` |
| `experiment_freezing.py` | `figures/tl_freezing_vs_datasize.png`, `reports/experiment_freezing_log.txt` |

## 재현성 (Seed)

모든 스크립트는 `--seed` 옵션을 지원하며, 생략하면 기본 시드 **0**을 사용합니다. 시드는 `random`, NumPy, PyTorch에 모두 적용되고, 트랙 A에서는 CIFAR-10에서 Train/Validation 이미지를 뽑는 데도 쓰입니다. 이 README와 리포트의 모든 수치는 기본 시드로 얻은 결과입니다.

| 스크립트 | 기본 시드 | 시드 변경 예시 |
|---|---|---|
| `train_timeseries.py` | 0 | `python train_timeseries.py --target return --seed 1` |
| `bonus_hparam_search.py` | 0 | `python bonus_hparam_search.py --seed 1 --trials 40` |
| `train_transfer.py` | 0 | `python train_transfer.py --strategy partial --seed 1` |
| `extract_errors.py` | 0 (태깅 표본 추출) | `python extract_errors.py --name partial --seed 1 --force` |
| `experiment_freezing.py` | 0, 1, 2 (3개 평균) | — |

트랙 B 데이터는 `data/AAPL_2015-01-01_2025-12-31.csv`에 저장되어 있어 인터넷 없이도 같은 결과가 나옵니다. 새 데이터를 받으려면 `timeseries/data.py`의 `load_prices(refresh=True)`를 사용합니다. 트랙 A는 Apple MPS에서 같은 시드로 두 번 실행해 같은 결과를 확인했지만, GPU 종류(CUDA 등)가 다르면 소수점 수준의 차이가 날 수 있습니다.

## 프로젝트 구조

```
A6-2/
├── timeseries/                # 트랙 B
│   ├── data.py                # 로드, 피쳐 생성, 시간순 분할, Train 전용 scaler, 윈도우 생성 (누수 방지)
│   ├── baselines.py           # Naive, SMA, EMA, 선형 회귀(추세 / 지연값)
│   ├── models.py              # LSTM/GRU (+ Attention)
│   └── metrics.py             # MAE, RMSE, MAPE, 개선율
├── transfer/                  # 트랙 A
│   ├── data.py                # CIFAR-10 4개 클래스 Few-shot 추출, 증강
│   └── models.py              # ResNet18 + Layer Freezing 전략 (linear_probe / partial / full / scratch)
├── tests/test_leakage.py      # 누수 방지 체크포인트 단위 테스트
├── run_baselines.py           # 트랙 B 1단계: 베이스라인
├── train_timeseries.py        # 트랙 B 2단계: LSTM/GRU
├── compare_timeseries.py      # 트랙 B 3단계: 비교표·그래프
├── bonus_hparam_search.py     # 보너스: Random Search
├── analyze_gradient_flow.py   # 일반 RNN vs LSTM/GRU 기울기 소실 측정
├── train_transfer.py          # 트랙 A: 전이 학습
├── extract_errors.py          # 트랙 A: 오분류 추출 + 태깅표
├── make_error_gallery.py      # 트랙 A: 태그 통계 + 갤러리
├── experiment_freezing.py     # 트랙 A: 데이터 크기 × Freezing 전략
├── plot_style.py              # 그래프 한글 폰트 설정
├── utils.py                   # 시드 고정, 로그 저장
├── data/                      # AAPL 일봉 CSV (오프라인 재현용)
├── errors/                    # 오분류 이미지 원본 (태깅용)
├── figures/                   # 생성된 그래프
└── reports/                   # 리포트(*.md), 실행 로그(*_log.txt), 결과(results/*.json)
```

## 실험 결과 요약

### 트랙 B — 시계열: "모델보다 문제 정의가 중요했다"

![예측 vs 실제](figures/ts_pred_vs_actual.png)

| 모델 | Test MAE | Test RMSE | Test MAPE(%) |
|---|---|---|---|
| Naive | 2.3828 | 3.5257 | 1.1257 |
| SMA(5) | 4.0379 | 5.5735 | 1.9042 |
| EMA(0.5) | 2.9866 | 4.2379 | 1.4098 |
| LinReg(지연값5) | 2.3979 | 3.5486 | 1.1337 |
| LSTM(가격 직접, 개선 전) | 11.6109 | 15.1928 | 4.9628 |
| **GRU(수익률, 최종)** | **2.3862** | **3.5351** | **1.1285** |

* **가격을 직접 예측한 LSTM은 Test에서 무너졌습니다.** Test 가격(163~285달러)이 Train 범위(20~178달러)를 벗어나서입니다. 누수를 막으려고 Train 통계로만 정규화한 결과이며, 예측 대상을 **로그 수익률**로 바꾸자 MAE가 79% 줄었습니다.
* **최종 GRU는 SMA·EMA보다 20~66% 정확하지만 Naive와는 동급입니다(−0.15%).** 과거 가격만으로는 다음 날 수익률을 거의 예측할 수 없기 때문입니다(무작위 보행). Random Search와 Attention도 이 한계를 넘지 못했습니다. 자세한 분석은 [`reports/BASELINE_COMPARISON.md`](reports/BASELINE_COMPARISON.md)에 있습니다.

### 트랙 A — 전이 학습: High Variance

![partial 학습 곡선](figures/tl_curves_partial.png)

| 전략 | 학습 파라미터 | Train 정확도 | Validation 정확도 | Test 정확도 |
|---|---|---|---|---|
| 사전학습 없음 (scratch) | 1,118만 | 60.6% | 41.9% | 43.58% |
| Linear Probing (fc만) | 2,052 | 99.4% | 77.5% | 77.30% |
| 부분 미세 조정 (layer4+fc) | 840만 | 100% | 76.3% | **78.50%** |
| 전체 미세 조정 | 1,118만 | 100% | 73.1% | 71.88% |
| 부분 미세 조정 + 밝기 증강 | 840만 | 100% | 78.1% | **78.85%** |

* 사전학습 없이 160장으로 학습하면 **High Bias**(Train 60%)입니다. 사전학습 모델을 쓰는 것만으로 35%p가 오릅니다.
* 사전학습 모델은 모두 **High Variance**(Train 100% vs Validation 73~78%)이며, 학습하는 층이 많을수록 격차가 커집니다. 클래스당 40장에서는 마지막 블록만 푸는 부분 미세 조정이 가장 좋았고, 전체 미세 조정이 가장 나빴습니다.
![데이터 크기별 Freezing 전략](figures/tl_freezing_vs_datasize.png)

* **데이터 크기 실험(시드 3개 평균):** 클래스당 10장 → 40장으로 늘리면 모든 전략이 10~14%p 오릅니다. 증강·정규화 효과(±1%p)보다 10배 이상 큽니다. 데이터가 적을수록 더 많이 동결하는 것이 유리합니다.
* 가장 큰 혼동은 고양이 ↔ 개(오류의 34%)입니다. 태깅한 60건 중 41.7%가 배경/잡음(특히 머리·얼굴만 보이는 구도)이었고 어두운 조명은 6.7%뿐이었습니다. 태그가 가리킨 crop 증강은 Validation에서 효과가 없었고, 오류의 75%는 증강보다 데이터 양이 필요한 유형이었습니다. 원인 분석은 [`reports/ERROR_ANALYSIS.md`](reports/ERROR_ANALYSIS.md), 진단 전체는 [`reports/DIAGNOSIS_REPORT.md`](reports/DIAGNOSIS_REPORT.md)에 있습니다.

## 리포트

| 리포트 | 내용 |
|---|---|
| [`reports/DIAGNOSIS_REPORT.md`](reports/DIAGNOSIS_REPORT.md) | 편향/분산 진단과 해결 전략 (두 트랙) |
| [`reports/ERROR_ANALYSIS.md`](reports/ERROR_ANALYSIS.md) | 오분류 태깅 절차, 혼동 행렬, 태그 통계, 갤러리, 개선 실험 |
| [`reports/error_analysis_table.csv`](reports/error_analysis_table.csv) | 오차 분석표 (60건) |
| [`reports/BASELINE_COMPARISON.md`](reports/BASELINE_COMPARISON.md) | 딥러닝 vs 베이스라인 비교표와 개선율 |
| [`reports/LEAKAGE_PREVENTION.md`](reports/LEAKAGE_PREVENTION.md) | 시계열 데이터 누수 방지 근거 |
| [`reports/LSTM_ARCHITECTURE.md`](reports/LSTM_ARCHITECTURE.md) | LSTM 셀 상태·게이트·기울기 소실 완화 (측정 포함), CNN vs RNN 구조 비교 |

## 준수한 제약 사항

* Python 3.10 이상, PyTorch를 사용했습니다.
* 베이스라인(`run_baselines.py`)을 딥러닝 모델보다 **먼저** 구현하고 측정했습니다 (커밋 순서로도 확인 가능).
* 시계열은 시간순 분할, Train 전용 scaler, Look-ahead 없는 윈도우를 사용하며 시계열 증강은 적용하지 않았습니다.
* 오차 분석의 실패 원인은 이미지를 한 장씩 직접 보고 태깅했습니다(1차 태깅: Claude, 이후 사람이 60장 모두 검토하고 2건 수정 — `error_analysis_table.csv`의 `메모` 열). 코드는 원인을 자동으로 판단하지 않습니다.
* **모델·하이퍼파라미터·처방은 모두 Validation 성능으로 선택했습니다.** (SMA 창·EMA α·최종 RNN·Random Search 설정·증강 처방 모두 해당) 학습 스크립트(`train_timeseries.py`, `train_transfer.py`)는 **모든 후보 모델을 Test 세트로도 평가해** 로그와 결과 파일에 남기지만, 그 Test 점수로 모델을 고르지는 않았습니다. 베이스라인 비교표와 Freezing 전략 비교표에 여러 모델의 Test 점수가 나오는 것은 미션이 요구한 "같은 Test 구간에서의 성능 비교"를 위한 것입니다.
* 문서와 그래프의 용어는 Train / Validation / Test로 통일했습니다.
* 그래프의 한글은 `plot_style.py`가 운영체제에 맞는 한글 폰트를 자동으로 선택하여 표시합니다.
