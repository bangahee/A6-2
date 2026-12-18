"""
timeseries/metrics.py
=====================
MAE, RMSE, MAPE(%)와 베이스라인 대비 개선율을 계산합니다. 모두 원래 가격(달러) 단위로 계산합니다.
"""

import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def all_metrics(y, p):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p)}


def improvement(model_value, baseline_value):
    """양수면 모델이 베이스라인보다 그만큼(%) 오차가 작다는 뜻입니다."""
    return (baseline_value - model_value) / baseline_value * 100
