"""
timeseries/data.py
==================
주가 데이터 로드, 피쳐 생성, 시간순 분할, 정규화, 윈도우 생성을 담당합니다.

데이터 누수(Data Leakage) 방지 원칙이 모두 이 파일에 구현되어 있습니다.
    1. 시간순 분할      : chronological_split()  — shuffle 없이 앞 70% / 10% / 20%
    2. 전처리 Fit 구간  : fit_scaler()           — Train 구간 행만으로 평균·표준편차 계산
    3. 윈도우 생성 규칙 : make_windows()         — 입력은 t-window ~ t-1, 타깃은 t (assert로 검사)
    4. 피쳐 생성 시점   : make_features()        — 분할 전에 생성하되, t행의 피쳐는 t일과 t-1일 값만 사용
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "AAPL_2015-01-01_2025-12-31.csv"
SPLIT_RATIOS = (0.7, 0.1, 0.2)   # Train / Validation / Test


def load_prices(csv_path=DEFAULT_CSV, ticker="AAPL", start="2015-01-01", end="2026-01-01", refresh=False):
    """일봉 OHLCV를 반환합니다. CSV가 있으면 그대로 읽고(재현성), 없거나 refresh=True면 yfinance로 받습니다."""
    csv_path = Path(csv_path)
    if refresh or not csv_path.exists():
        import yfinance as yf   # 인터넷이 필요할 때만 import
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.index.name = "Date"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.dropna().to_csv(csv_path, float_format="%.6f")
    df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
    return df.dropna()   # 결측치 제거 (데이터 품질 관리)


def make_features(df):
    """
    분할 전에 피쳐를 만듭니다. t행의 모든 피쳐는 t일 장 마감 시점까지 알 수 있는 값만 사용합니다.
        ret     = log(Close_t / Close_{t-1})        로그 수익률
        vol_chg = log(Volume_t / Volume_{t-1})      거래량 변화율
        hl      = (High_t - Low_t) / Close_t        일중 변동폭
    shift(1)은 과거 방향(t-1)만 참조하므로 미래 값이 섞이지 않습니다.
    모델 입력은 make_windows()에서 t-1행까지만 잘라 쓰므로, t일을 예측할 때 t일 값은 입력에 들어가지 않습니다.
    """
    out = pd.DataFrame(index=df.index)
    out["close"] = df["Close"]
    out["ret"] = np.log(df["Close"] / df["Close"].shift(1))
    out["vol_chg"] = np.log(df["Volume"] / df["Volume"].shift(1))
    out["hl"] = (df["High"] - df["Low"]) / df["Close"]
    out = out.replace([np.inf, -np.inf], np.nan).dropna()   # 첫 행(shift로 생긴 NaN) 제거
    return out


def chronological_split(n, ratios=SPLIT_RATIOS):
    """시간 순서를 유지한 채 [0, a) / [a, b) / [b, n) 경계를 반환합니다. (shuffle 금지)"""
    a = int(n * ratios[0])
    b = int(n * (ratios[0] + ratios[1]))
    return a, b


class Standardizer:
    """sklearn StandardScaler와 같은 동작. fit()은 Train 구간에서 한 번만 호출합니다."""

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0) + 1e-12
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_

    def inverse_transform(self, z):
        return np.asarray(z, dtype=np.float64) * self.std_ + self.mean_


def fit_scaler(values, train_end):
    """Train 구간([0, train_end)) 행만으로 scaler를 fit합니다. Validation/Test는 transform만 합니다."""
    return Standardizer().fit(values[:train_end])


def make_windows(features, target, target_idx, window):
    """
    각 타깃 시점 t에 대해 입력 X = features[t-window : t], 정답 y = target[t]를 만듭니다.
    슬라이스 끝(t)은 포함되지 않으므로 입력의 마지막 시점은 t-1입니다. (Look-ahead Bias 방지)
    """
    X, y, used = [], [], []
    for t in target_idx:
        if t - window < 0:
            continue
        x = features[t - window:t]
        assert x.shape[0] == window and t - 1 < t, "입력 윈도우가 타깃 시점을 침범했습니다"
        X.append(x)
        y.append(target[t])
        used.append(t)
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.float32), np.asarray(used)


FEATURE_SETS = {
    # target="price"  : 정규화한 종가 수준을 그대로 입력·예측 (직접 예측)
    "price": ["close"],
    # target="return" : 정상성(stationary) 피쳐로 다음 날 로그 수익률을 예측한 뒤 가격으로 복원
    "return": ["ret", "vol_chg", "hl"],
}


def prepare(target="return", window=30, csv_path=DEFAULT_CSV):
    """학습에 필요한 모든 배열을 만들어 dict로 반환합니다."""
    feats = make_features(load_prices(csv_path))
    n = len(feats)
    train_end, valid_end = chronological_split(n)

    cols = FEATURE_SETS[target]
    x_scaler = fit_scaler(feats[cols].values, train_end)
    X_all = x_scaler.transform(feats[cols].values)

    tcol = "close" if target == "price" else "ret"
    y_scaler = fit_scaler(feats[[tcol]].values, train_end)
    y_all = y_scaler.transform(feats[[tcol]].values)[:, 0]

    splits = {
        "train": np.arange(0, train_end),
        "validation": np.arange(train_end, valid_end),
        "test": np.arange(valid_end, n),
    }
    out = {"feats": feats, "train_end": train_end, "valid_end": valid_end,
           "y_scaler": y_scaler, "x_scaler": x_scaler, "target": target}
    for name, idx in splits.items():
        out[name] = make_windows(X_all, y_all, idx, window)
    return out


def to_price(pred_scaled, used_idx, data):
    """모델 출력(정규화된 값)을 원래 가격(달러)으로 되돌립니다."""
    raw = data["y_scaler"].inverse_transform(np.asarray(pred_scaled).reshape(-1, 1))[:, 0]
    if data["target"] == "price":
        return raw
    prev_close = data["feats"]["close"].values[used_idx - 1]   # t-1일 실제 종가 (나이브와 같은 정보)
    return prev_close * np.exp(raw)
