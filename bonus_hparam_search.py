"""
bonus_hparam_search.py
======================
[보너스 1] Grid Search 대신 Random Search로 시계열 모델(수익률 예측)의 하이퍼파라미터를 탐색합니다.

탐색 공간 (각 시행마다 독립적으로 무작위 추출):
    lr            : 로그 균등 [1e-4, 3e-3]
    hidden        : {16, 32, 64, 128}
    layers        : {1, 2, 3}
    dropout       : 균등 [0.0, 0.5]
    window        : {10, 20, 30, 60}   ※ 기본 시드(0)의 24회 시행에서는 60이 한 번도 뽑히지 않았음 (10·20·30만 탐색됨)
    weight_decay  : 로그 균등 [1e-6, 1e-3]
    cell          : {lstm, gru}
목표   : Validation MAE (달러) 최소화. Test는 최종 1회만 평가합니다.

Random Search는 중요한 파라미터 축을 Grid보다 더 촘촘하게 훑을 수 있습니다
(Grid 3x3이면 각 축에 값이 3개뿐이지만, Random 9회면 각 축에 서로 다른 값이 9개).

사용법:
    python bonus_hparam_search.py                 # 24회 시행 (약 3~5분)
    python bonus_hparam_search.py --trials 40 --seed 1
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from plot_style import use_korean_font
from timeseries.data import prepare, to_price
from timeseries.metrics import all_metrics
from train_timeseries import build_parser, predict, train
from utils import FIGURES, REPORTS, RESULTS, Logger, save_json, set_seed

NUMERIC = ["lr", "hidden", "layers", "dropout", "window", "weight_decay"]


def sample(rng):
    return {
        "lr": float(10 ** rng.uniform(-4, np.log10(3e-3))),
        "hidden": int(rng.choice([16, 32, 64, 128])),
        "layers": int(rng.choice([1, 2, 3])),
        "dropout": float(rng.uniform(0, 0.5)),
        "window": int(rng.choice([10, 20, 30, 60])),
        "weight_decay": float(10 ** rng.uniform(-6, -3)),
        "cell": str(rng.choice(["lstm", "gru"])),
    }


def run(cfg, seed, split_names=("validation",)):
    args = build_parser().parse_args([])
    for k, v in cfg.items():
        setattr(args, k, v)
    args.target, args.seed = "return", seed
    set_seed(seed)
    data = prepare("return", args.window)
    model, _, best_epoch = train(args, data, log=lambda *a: None)
    out = {"best_epoch": best_epoch}
    for s in split_names:
        X, _, idx = data[s]
        out[s] = all_metrics(data["feats"]["close"].values[idx], to_price(predict(model, X), idx, data))
    return out


def main():
    ap = argparse.ArgumentParser(description="Random Search 하이퍼파라미터 탐색")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    use_korean_font()
    log = Logger(REPORTS / "bonus_hparam_search_log.txt")
    rng = np.random.default_rng(a.seed)

    trials = []
    for i in range(1, a.trials + 1):
        cfg = sample(rng)
        r = run(cfg, a.seed)
        trials.append({**cfg, "validation_MAE": r["validation"]["MAE"], "best_epoch": r["best_epoch"]})
        log(f"[{i:2d}/{a.trials}] Validation MAE {r['validation']['MAE']:.4f} | "
            + ", ".join(f"{k}={v:.2g}" if isinstance(v, float) else f"{k}={v}" for k, v in cfg.items()))

    best = min(trials, key=lambda t: t["validation_MAE"])
    cfg = {k: best[k] for k in ("lr", "hidden", "layers", "dropout", "window", "weight_decay", "cell")}
    final = run(cfg, a.seed, ("validation", "test"))
    log(f"\n최적 설정 (Validation MAE 기준): {cfg}")
    log(f"Validation MAE {final['validation']['MAE']:.4f} | Test MAE {final['test']['MAE']:.4f} | "
        f"Test RMSE {final['test']['RMSE']:.4f} | Test MAPE {final['test']['MAPE']:.4f}%")

    # 파라미터 영향도: Validation MAE와의 스피어만 순위 상관계수 절댓값
    y = np.array([t["validation_MAE"] for t in trials])
    imp = {}
    for p in NUMERIC:
        x = np.array([t[p] for t in trials], dtype=float)
        imp[p] = abs(spearmanr(x, y).statistic) if np.std(x) > 0 else 0.0
    cell_gap = abs(np.mean([t["validation_MAE"] for t in trials if t["cell"] == "lstm"] or [np.nan])
                   - np.mean([t["validation_MAE"] for t in trials if t["cell"] == "gru"] or [np.nan]))
    log("\n파라미터 영향도 (|Spearman ρ|, Validation MAE와의 순위 상관)")
    for p, v in sorted(imp.items(), key=lambda kv: -kv[1]):
        log(f"  {p:<13} {v:.3f}")
    log(f"  cell(LSTM vs GRU) 평균 Validation MAE 차이: {cell_gap:.4f}")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, p in zip(axes.flat, NUMERIC):
        x = np.array([t[p] for t in trials], dtype=float)
        ax.scatter(x, y, c=["#d62728" if t is best else "#1f77b4" for t in trials])
        if p in ("lr", "weight_decay"):
            ax.set_xscale("log")
        ax.set_xlabel(p)
        ax.set_ylabel("Validation MAE")
        ax.set_title(f"{p}  (순위상관 {imp[p]:.2f})")
        ax.grid(alpha=0.3)
    ax = axes.flat[6]
    ax.plot(np.arange(1, len(y) + 1), np.minimum.accumulate(y), "o-")
    ax.set_xlabel("시행 횟수")
    ax.set_ylabel("지금까지 최소 Validation MAE")
    ax.set_title("탐색 진행 (best-so-far)")
    ax.grid(alpha=0.3)
    ax = axes.flat[7]
    order = sorted(imp, key=lambda k: imp[k])
    ax.barh(order, [imp[k] for k in order])
    ax.set_title("파라미터 영향도 (|Spearman 순위상관|)")
    fig.suptitle("Random Search 결과 (빨간 점 = 최적 시행)")
    fig.tight_layout()
    fig.savefig(FIGURES / "bonus_hparam_search.png", dpi=150)
    plt.close(fig)
    save_json({"trials": trials, "best": cfg, "final": final, "importance": imp}, RESULTS / "bonus_hparam_search.json")
    log("저장: figures/bonus_hparam_search.png, reports/results/bonus_hparam_search.json")
    log.close()


if __name__ == "__main__":
    main()
