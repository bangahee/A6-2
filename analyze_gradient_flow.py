"""
analyze_gradient_flow.py
========================
기울기 소실(Vanishing Gradient)을 직접 측정합니다: 일반 RNN vs LSTM vs GRU.

같은 Train 윈도우(AAPL 수익률 피쳐)를 넣고, 마지막 시점 출력으로 만든 Loss를 역전파한 뒤
각 입력 시점 x_t에 도달한 기울기의 크기 ‖∂L/∂x_t‖ 를 시점별로 비교합니다.
마지막 시점(t = window)에서 멀어질수록 기울기가 얼마나 줄어드는지가 "얼마나 먼 과거까지 학습 신호가 전달되는가"를 보여 줍니다.

비교는 학습 전(초기화 직후) 모델로 하며, 시드 0~4 (5개)의 평균입니다.
LSTM은 PyTorch 기본 초기화에 더해 Forget Gate 편향을 1로 두는 일반적인 설정도 함께 측정합니다.

생성 파일:
    figures/gradient_flow_rnn_lstm.png
    reports/gradient_flow_log.txt

사용법:
    python analyze_gradient_flow.py
    python analyze_gradient_flow.py --window 60
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch
import torch.nn as nn

from plot_style import use_korean_font
from timeseries.data import prepare
from utils import FIGURES, REPORTS, Logger


class Net(nn.Module):
    def __init__(self, cell, n_features, hidden=64, forget_bias=None):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(n_features, hidden, batch_first=True)
        if cell == "lstm" and forget_bias is not None:
            # PyTorch LSTM 편향 순서: [입력, 망각(forget), 셀 후보, 출력] 게이트
            for name, b in self.rnn.named_parameters():
                if "bias" in name:
                    with torch.no_grad():
                        b[hidden:2 * hidden] = forget_bias / 2   # bias_ih + bias_hh 합이 forget_bias
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(h[:, -1]).squeeze(-1)


def grad_per_step(model, X, y):
    x = torch.from_numpy(X).requires_grad_(True)
    loss = ((model(x) - torch.from_numpy(y)) ** 2).mean()
    loss.backward()
    return x.grad.norm(dim=2).mean(dim=0).numpy()   # (window,) 시점별 평균 기울기 크기


def main():
    ap = argparse.ArgumentParser(description="RNN/LSTM/GRU 기울기 흐름 측정")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--n-seeds", type=int, default=5)
    args = ap.parse_args()
    use_korean_font()
    log = Logger(REPORTS / "gradient_flow_log.txt")

    data = prepare("return", args.window)
    X, y, _ = data["train"]
    X, y = X[:512], y[:512]
    configs = {"일반 RNN (tanh)": ("rnn", None), "LSTM (기본 초기화)": ("lstm", None),
               "LSTM (Forget 편향=1)": ("lstm", 1.0), "GRU": ("gru", None)}
    curves = {}
    for label, (cell, fb) in configs.items():
        g = []
        for seed in range(args.n_seeds):
            torch.manual_seed(seed)
            g.append(grad_per_step(Net(cell, X.shape[2], forget_bias=fb), X, y))
        g = np.mean(g, axis=0)
        curves[label] = g / g[-1]                          # 마지막 시점 기울기 = 1로 정규화
    lags = np.arange(args.window - 1, -1, -1)              # 0 = 가장 최근(t-1), window-1 = 가장 먼 과거

    log(f"윈도우 {args.window}일, Train 윈도우 512개, 시드 {args.n_seeds}개 평균. "
        f"값 = ‖∂L/∂x‖ (가장 최근 시점을 1로 정규화)\n")
    show = [0, 4, 9, 19, 29, args.window - 1]
    log(f"{'모델':<22}" + "".join(f"{f'{k+1}일 전':>12}" for k in show))
    for label, c in curves.items():
        log(f"{label:<22}" + "".join(f"{c[args.window - 1 - k]:>12.2e}" for k in show))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, c in curves.items():
        ax.semilogy(lags + 1, c, label=label, lw=2)
    ax.set_xlabel("입력 시점 (며칠 전 값인가)")
    ax.set_ylabel("기울기 크기 ‖∂L/∂x_t‖ (가장 최근 = 1, 로그 축)")
    ax.set_title("과거 시점으로 갈수록 기울기가 얼마나 줄어드는가 (학습 전, 시드 5개 평균)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))   # 1e-08 형식 (한글 폰트에 없는 수식 기호 회피)
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "gradient_flow_rnn_lstm.png", dpi=150)
    plt.close(fig)
    log("\n저장: figures/gradient_flow_rnn_lstm.png")
    log.close()


if __name__ == "__main__":
    main()
