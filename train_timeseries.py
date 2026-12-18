"""
train_timeseries.py
===================
[트랙 B · 2단계] LSTM/GRU로 AAPL 다음 날 종가를 예측합니다. (run_baselines.py를 먼저 실행할 것)

입력   : 직전 window(기본 30)일의 피쳐 → 다음 날 1개 값
타깃   : --target price   정규화한 종가를 직접 예측
         --target return  다음 날 로그 수익률을 예측 → ŷ(t) = y(t-1)·exp(r̂(t))로 가격 복원
손실   : MSE (정규화된 값 기준), 최적화: Adam
학습   : Validation Loss 기준 Early Stopping, 가장 좋은 Epoch의 가중치로 복원
평가   : 베이스라인과 같은 Test 구간에서 달러 단위 MAE, RMSE, MAPE(%)

사용법:
    python train_timeseries.py --target price  --name lstm_price
    python train_timeseries.py --target return --name lstm_return
    python train_timeseries.py --target return --cell gru --name gru_return
    python train_timeseries.py --target return --attention --name lstm_attn_return   # 보너스
"""

import argparse
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from plot_style import use_korean_font
from timeseries.data import FEATURE_SETS, prepare, to_price
from timeseries.metrics import all_metrics
from timeseries.models import RNNForecaster
from utils import FIGURES, REPORTS, RESULTS, Logger, save_json, set_seed


@torch.no_grad()
def predict(model, X, batch=512):
    model.eval()
    return torch.cat([model(torch.from_numpy(X[i:i + batch])) for i in range(0, len(X), batch)]).numpy()


def mse(model, X, y):
    return float(np.mean((predict(model, X) - y) ** 2))


def train(args, data, log=print):
    Xtr, ytr, _ = data["train"]
    Xva, yva, _ = data["validation"]
    model = RNNForecaster(Xtr.shape[2], args.hidden, args.layers, args.dropout, args.cell, args.attention)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    g = torch.Generator().manual_seed(args.seed)
    # 윈도우 단위 셔플은 Train 구간 '내부'에서만 일어나므로 시간순 분할(누수 방지)과 무관합니다.
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=args.batch_size, shuffle=True, generator=g)
    loss_fn = nn.MSELoss()
    hist = {"train": [], "validation": []}
    best, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        # Dropout을 끈 상태에서 Train/Validation Loss를 같은 방식으로 측정해야 격차(Gap)를 공정하게 비교할 수 있음
        tr, va = mse(model, Xtr, ytr), mse(model, Xva, yva)
        hist["train"].append(tr)
        hist["validation"].append(va)
        if va < best - 1e-6:
            best, best_state, best_epoch, wait = va, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
        if epoch == 1 or epoch % 10 == 0:
            log(f"Epoch {epoch:3d} | Train Loss {tr:.5f} | Validation Loss {va:.5f}")
        if wait >= args.patience:
            log(f"Early Stopping: {epoch} Epoch (최적 Epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    return model, hist, best_epoch


def plot_loss(hist, best_epoch, title, path):
    use_korean_font()
    fig, ax = plt.subplots(figsize=(7, 4))
    ep = np.arange(1, len(hist["train"]) + 1)
    ax.plot(ep, hist["train"], label="Train Loss")
    ax.plot(ep, hist["validation"], label="Validation Loss")
    ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"최적 Epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (정규화 단위)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_parser():
    ap = argparse.ArgumentParser(description="LSTM/GRU 시계열 예측")
    ap.add_argument("--name", default=None, help="결과 파일 이름 (기본: <cell>_<target>)")
    ap.add_argument("--target", default="return", choices=list(FEATURE_SETS))
    ap.add_argument("--cell", default="lstm", choices=["lstm", "gru"])
    ap.add_argument("--attention", action="store_true", help="보너스: Attention 레이어 추가")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="가중치 초기화·미니배치 셔플용 시드 (기본값 0)")
    return ap


def main():
    args = build_parser().parse_args()
    name = args.name or f"{args.cell}_{args.target}"
    set_seed(args.seed)
    torch.set_num_threads(4)
    log = Logger(REPORTS / f"ts_{name}_log.txt")
    log(f"설정: {vars(args)}")

    data = prepare(args.target, args.window)
    log(f"윈도우 수: Train {len(data['train'][1])} | Validation {len(data['validation'][1])} | "
        f"Test {len(data['test'][1])}")
    model, hist, best_epoch = train(args, data, log)

    out = {"name": name, "args": vars(args), "best_epoch": best_epoch, "history": hist}
    for split in ("train", "validation", "test"):
        X, y, idx = data[split]
        p = predict(model, X)
        price_pred = to_price(p, idx, data)
        actual = data["feats"]["close"].values[idx]
        out[split] = {"loss": float(np.mean((p - y) ** 2)), **all_metrics(actual, price_pred)}
        if split == "test":
            out["test_pred"] = price_pred.round(4).tolist()
            out["test_dates"] = data["feats"].index[idx].strftime("%Y-%m-%d").tolist()
    log(f"\n최적 Epoch {best_epoch}")
    for split in ("train", "validation", "test"):
        r = out[split]
        log(f"{split:<10} Loss {r['loss']:.5f} | MAE {r['MAE']:.4f} | RMSE {r['RMSE']:.4f} | MAPE {r['MAPE']:.4f}%")

    plot_loss(hist, best_epoch, f"Train/Validation Loss 곡선 — {name}", FIGURES / f"ts_loss_{name}.png")
    save_json(out, RESULTS / f"ts_{name}.json")
    log(f"저장: figures/ts_loss_{name}.png, reports/results/ts_{name}.json")
    log.close()


if __name__ == "__main__":
    main()
