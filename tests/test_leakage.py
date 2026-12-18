"""
tests/test_leakage.py
=====================
데이터 누수(Data Leakage) 방지 체크포인트 4가지를 코드로 검증합니다.

실행: python -m unittest discover tests -v
"""

import unittest

import numpy as np
import pandas as pd

from timeseries.baselines import ema, naive, sma
from timeseries.data import chronological_split, fit_scaler, load_prices, make_features, make_windows, prepare


class TestLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.feats = make_features(load_prices())
        cls.n = len(cls.feats)
        cls.train_end, cls.valid_end = chronological_split(cls.n)

    def test_1_chronological_split(self):
        """1. 시간순 분할: Train의 마지막 날 < Validation의 첫날, Validation의 마지막 날 < Test의 첫날."""
        d = self.feats.index
        self.assertTrue(d.is_monotonic_increasing)
        self.assertLess(d[self.train_end - 1], d[self.train_end])
        self.assertLess(d[self.valid_end - 1], d[self.valid_end])
        self.assertEqual(self.train_end, int(self.n * 0.7))
        self.assertEqual(self.valid_end, int(self.n * 0.8))

    def test_2_scaler_fit_on_train_only(self):
        """2. 전처리 Fit 구간: scaler 통계가 Train 구간 통계와 같고, 전체 구간 통계와는 다름."""
        x = self.feats[["close"]].values
        sc = fit_scaler(x, self.train_end)
        np.testing.assert_allclose(sc.mean_, x[:self.train_end].mean(axis=0))
        self.assertGreater(abs(sc.mean_[0] - x.mean()), 1.0)   # 전체 평균을 썼다면 같아졌을 것
        # Test 값을 바꿔도 scaler는 변하지 않아야 함
        x2 = x.copy()
        x2[self.valid_end:] *= 10
        np.testing.assert_allclose(fit_scaler(x2, self.train_end).mean_, sc.mean_)

    def test_3_no_lookahead_in_windows(self):
        """3. 윈도우 생성: 타깃 t의 입력은 정확히 t-window ~ t-1."""
        feats = np.arange(100, dtype=float).reshape(-1, 1)   # 값 = 시점 번호
        X, y, idx = make_windows(feats, np.arange(100.0), np.arange(50, 60), window=10)
        for x, t in zip(X, idx):
            self.assertEqual(x[-1, 0], t - 1)
            self.assertEqual(x[0, 0], t - 10)
            self.assertLess(x.max(), t)

    def test_4_features_use_only_past(self):
        """4. 피쳐 생성 시점: t 이후 값을 바꿔도 t까지의 피쳐는 그대로여야 함."""
        raw = load_prices()
        cut = 1000
        raw2 = raw.copy()
        raw2.iloc[cut + 1:, :] *= 3.0           # 미래 값 조작
        f1, f2 = make_features(raw), make_features(raw2)
        pd.testing.assert_frame_equal(f1.iloc[:cut], f2.iloc[:cut])

    def test_baselines_use_only_past(self):
        """베이스라인: t일 예측값이 t일 이후 실제값에 영향을 받지 않음."""
        c = np.random.default_rng(0).normal(100, 5, 200)
        c2 = c.copy()
        c2[150:] = 0
        for f in (naive, lambda v: sma(v, 5), lambda v: ema(v, 0.3)):
            np.testing.assert_allclose(f(c)[:151], f(c2)[:151])

    def test_prepare_shapes(self):
        """Test 윈도우의 타깃 날짜는 모두 Test 구간 안에 있어야 함."""
        data = prepare("return", 30)
        _, _, idx = data["test"]
        self.assertEqual(idx.min(), data["valid_end"])
        self.assertEqual(idx.max(), self.n - 1)


if __name__ == "__main__":
    unittest.main()
