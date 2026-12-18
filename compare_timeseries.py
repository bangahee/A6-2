"""
compare_timeseries.py
=====================
[트랙 B · 3단계] 베이스라인과 딥러닝 모델의 Test 성능을 한 표와 그래프로 비교합니다.
(run_baselines.py, train_timeseries.py를 먼저 실행해야 합니다.)

최종 딥러닝 모델은 Test가 아니라 Validation MAE가 가장 낮은 모델로 고릅니다. (Test 정보로 모델을 고르면 누수)

생성 파일:
    figures/ts_baseline_bar.png       베이스라인 비교 막대그래프 (MAE / RMSE)
    figures/ts_pred_vs_actual.png     예측 vs 실제 (실제=파란선, 예측=빨간선)
    reports/comparison_log.txt        비교표(Markdown)와 개선율

사용법:
    python compare_timeseries.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from plot_style import use_korean_font
from timeseries.metrics import improvement
from utils import FIGURES, REPORTS, RESULTS, Logger, load_json

DL_MODELS = {   # 결과 파일 이름: 표에 쓸 이름
    "lstm_price": "LSTM(가격 직접)",
    "lstm_return": "LSTM(수익률)",
    "gru_return": "GRU(수익률)",
    "lstm_return_reg": "LSTM(수익률, 정규화)",
    "lstm_attn_return": "LSTM+Attention(수익률)",
}


def main():
    argparse.ArgumentParser(description="베이스라인 vs 딥러닝 비교").parse_args()
    use_korean_font()
    log = Logger(REPORTS / "comparison_log.txt")
    base = load_json(RESULTS / "baselines.json")
    actual = np.array(base["test_actual"])
    dates = np.array(base["test_dates"], dtype="datetime64[D]")

    rows = {}   # 이름 -> (Validation MAE, Test 지표, Test 예측, 종류)
    for k, r in base["models"].items():
        rows[k] = (r["validation"]["MAE"], r["test"], np.array(r["test_pred"]), "베이스라인")
    for f, label in DL_MODELS.items():
        path = RESULTS / f"ts_{f}.json"
        if not path.exists():
            continue
        r = load_json(path)
        assert r["test_dates"] == base["test_dates"], "Test 구간이 베이스라인과 다릅니다"
        rows[label] = (r["validation"]["MAE"], r["test"], np.array(r["test_pred"]), "딥러닝")

    dl = [k for k, v in rows.items() if v[3] == "딥러닝"]
    best_dl = min(dl, key=lambda k: rows[k][0])
    log(f"Validation MAE 기준 최종 딥러닝 모델: {best_dl}\n")

    log("| 구분 | 모델 | Validation MAE | Test MAE | Test RMSE | Test MAPE(%) |")
    log("|---|---|---|---|---|---|")
    for k, (vm, t, _, kind) in sorted(rows.items(), key=lambda kv: kv[1][1]["MAE"]):
        mark = " ⭐" if k == best_dl else ""
        log(f"| {kind} | {k}{mark} | {vm:.4f} | {t['MAE']:.4f} | {t['RMSE']:.4f} | {t['MAPE']:.4f} |")

    log(f"\n**{best_dl} 의 베이스라인 대비 개선율 (양수 = 딥러닝이 더 정확)**\n")
    log("| 베이스라인 | MAE 개선율 | RMSE 개선율 | MAPE 개선율 |")
    log("|---|---|---|---|")
    bt = rows[best_dl][1]
    for k, (_, t, _, kind) in rows.items():
        if kind != "베이스라인":
            continue
        log(f"| {k} | {improvement(bt['MAE'], t['MAE']):+.2f}% | {improvement(bt['RMSE'], t['RMSE']):+.2f}% | "
            f"{improvement(bt['MAPE'], t['MAPE']):+.2f}% |")

    # 1) 베이스라인 비교 막대그래프
    order = sorted(rows, key=lambda k: rows[k][1]["MAE"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, metric in zip(axes, ("MAE", "RMSE")):
        vals = [rows[k][1][metric] for k in order]
        colors = ["#d62728" if k == best_dl else ("#ff9896" if rows[k][3] == "딥러닝" else "#1f77b4") for k in order]
        bars = ax.barh(order, vals, color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set_xlim(0, max(vals) * 1.15)
        ax.set_xlabel(f"Test {metric} (달러)")
        ax.set_title(f"Test {metric} — 낮을수록 좋음")
        ax.grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()
    fig.suptitle("베이스라인 vs 딥러닝 (파랑=베이스라인, 빨강=딥러닝, 진한 빨강=최종 모델)")
    fig.tight_layout()
    fig.savefig(FIGURES / "ts_baseline_bar.png", dpi=150)
    plt.close(fig)

    # 2) 예측 vs 실제 그래프
    pred = rows[best_dl][2]
    price_pred = rows["LSTM(가격 직접)"][2] if "LSTM(가격 직접)" in rows else None
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    ax = axes[0]
    ax.plot(dates, actual, color="blue", lw=1.2, label="실제 종가")
    ax.plot(dates, pred, color="red", lw=1.0, alpha=0.8, label=f"예측 — {best_dl}")
    if price_pred is not None:
        ax.plot(dates, price_pred, color="orange", lw=1.0, alpha=0.8, label="예측 — LSTM(가격 직접, 개선 전)")
    ax.set_title("Test 구간 전체: 예측 vs 실제")
    ax.set_ylabel("종가 (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    z = slice(-60, None)
    ax.plot(dates[z], actual[z], "o-", color="blue", ms=3, lw=1.2, label="실제 종가")
    ax.plot(dates[z], pred[z], "o-", color="red", ms=3, lw=1.0, label=f"예측 — {best_dl}")
    ax.plot(dates[z], np.array(rows["Naive"][2])[z], "--", color="gray", lw=1.0, label="Naive (y(t-1))")
    ax.set_title("마지막 60거래일 확대: 예측선이 실제선을 하루 늦게 따라가는 모습")
    ax.set_xlabel("날짜")
    ax.set_ylabel("종가 (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ts_pred_vs_actual.png", dpi=150)
    plt.close(fig)
    log("\n저장: figures/ts_baseline_bar.png, figures/ts_pred_vs_actual.png")
    log.close()


if __name__ == "__main__":
    main()
