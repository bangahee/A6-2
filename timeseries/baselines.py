"""
timeseries/baselines.py
=======================
딥러닝 모델과 비교할 베이스라인 4종. 모두 t일 예측에 t-1일까지의 실제 종가만 사용합니다.

    Naive        : ŷ(t) = y(t-1)
    SMA(n)       : ŷ(t) = (1/n) Σ_{i=1..n} y(t-i)
    EMA(α)       : ŷ(t) = α·y(t-1) + (1-α)·ŷ(t-1)
    선형 회귀    : (a) 시간 추세  ŷ(t) = a·t + b
                   (b) 지연값    ŷ(t) = w·[y(t-1), …, y(t-5)] + b
                   두 가지 모두 계수는 Train 구간에서만 추정합니다.
"""

import numpy as np
from sklearn.linear_model import LinearRegression


def naive(close):
    pred = np.full_like(close, np.nan)
    pred[1:] = close[:-1]
    return pred


def sma(close, n):
    pred = np.full_like(close, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(close)])
    for t in range(n, len(close)):
        pred[t] = (csum[t] - csum[t - n]) / n    # y(t-n) ~ y(t-1)의 평균
    return pred


def ema(close, alpha):
    pred = np.full_like(close, np.nan)
    pred[1] = close[0]
    for t in range(2, len(close)):
        pred[t] = alpha * close[t - 1] + (1 - alpha) * pred[t - 1]
    return pred


def linear_trend(close, train_end):
    t = np.arange(len(close)).reshape(-1, 1)
    reg = LinearRegression().fit(t[:train_end], close[:train_end])
    return reg.predict(t), reg


def linear_lag(close, train_end, n_lags=5):
    n = len(close)
    X = np.full((n, n_lags), np.nan)
    for k in range(1, n_lags + 1):
        X[k:, k - 1] = close[:-k]                # k번째 열 = y(t-k)
    rows = np.arange(n_lags, train_end)          # Train 구간 타깃만 사용
    reg = LinearRegression().fit(X[rows], close[rows])
    pred = np.full(n, np.nan)
    pred[n_lags:] = reg.predict(X[n_lags:])
    return pred, reg


def all_baselines(close, train_end):
    """{모델 이름: 전체 시점 예측 배열}. SMA/EMA는 미션 가이드의 파라미터를 모두 실험합니다."""
    preds = {"Naive": naive(close)}
    for n in (5, 10, 20):
        preds[f"SMA({n})"] = sma(close, n)
    for a in (0.1, 0.3, 0.5):
        preds[f"EMA({a})"] = ema(close, a)
    preds["LinReg(추세)"] = linear_trend(close, train_end)[0]
    preds["LinReg(지연값5)"] = linear_lag(close, train_end)[0]
    return preds
