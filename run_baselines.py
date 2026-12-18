"""
run_baselines.py
================
[트랙 B · 1단계] 딥러닝 모델을 학습하기 전에 베이스라인 성능을 먼저 측정합니다.

데이터 : AAPL 일봉 종가 (2015-01-02 ~ 2025-12-31, data/ 폴더의 CSV)
분할   : Train / Validation / Test = 7 / 1 / 2 (시간순)
모델   : Naive, SMA(5/10/20), EMA(0.1/0.3/0.5), 선형 회귀(시간 추세 / 지연값 5개)
평가   : 딥러닝 모델과 완전히 같은 Test 구간에서 MAE, RMSE, MAPE(%)

SMA 창 크기와 EMA α는 Validation MAE로 고르고, Test는 최종 보고에만 사용합니다.

사용법:
    python run_baselines.py              # reports/baselines_log.txt, reports/results/baselines.json 생성
"""

import argparse

import numpy as np

from timeseries.baselines import all_baselines
from timeseries.data import chronological_split, load_prices, make_features
from timeseries.metrics import all_metrics
from utils import RESULTS, REPORTS, Logger, save_json


def main():
    ap = argparse.ArgumentParser(description="시계열 베이스라인 성능 측정")
    ap.parse_args()
    log = Logger(REPORTS / "baselines_log.txt")

    feats = make_features(load_prices())
    close = feats["close"].values
    dates = feats.index.strftime("%Y-%m-%d").values
    n = len(close)
    train_end, valid_end = chronological_split(n)
    valid_idx, test_idx = np.arange(train_end, valid_end), np.arange(valid_end, n)

    log(f"전체 {n}일 | Train {dates[0]}~{dates[train_end-1]} ({train_end}일) | "
        f"Validation {dates[train_end]}~{dates[valid_end-1]} ({valid_end-train_end}일) | "
        f"Test {dates[valid_end]}~{dates[-1]} ({n-valid_end}일)")
    log(f"Train 종가 범위 {close[:train_end].min():.2f}~{close[:train_end].max():.2f} | "
        f"Test 종가 범위 {close[test_idx].min():.2f}~{close[test_idx].max():.2f}\n")

    preds = all_baselines(close, train_end)
    results = {}
    log(f"{'모델':<16}{'Validation MAE':>16}{'Test MAE':>12}{'Test RMSE':>12}{'Test MAPE(%)':>14}")
    for name, p in preds.items():
        v = all_metrics(close[valid_idx], p[valid_idx])
        t = all_metrics(close[test_idx], p[test_idx])
        results[name] = {"validation": v, "test": t, "test_pred": p[test_idx].round(4).tolist()}
        log(f"{name:<16}{v['MAE']:>16.4f}{t['MAE']:>12.4f}{t['RMSE']:>12.4f}{t['MAPE']:>14.4f}")

    best_sma = min((k for k in results if k.startswith("SMA")), key=lambda k: results[k]["validation"]["MAE"])
    best_ema = min((k for k in results if k.startswith("EMA")), key=lambda k: results[k]["validation"]["MAE"])
    log(f"\nValidation MAE 기준 선택: {best_sma}, {best_ema}")

    save_json({"test_dates": dates[test_idx].tolist(), "test_actual": close[test_idx].round(4).tolist(),
               "selected": {"SMA": best_sma, "EMA": best_ema}, "models": results},
              RESULTS / "baselines.json")
    log("저장: reports/results/baselines.json")
    log.close()


if __name__ == "__main__":
    main()
