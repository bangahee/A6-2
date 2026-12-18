"""
experiment_freezing.py
======================
[트랙 A] 데이터 크기에 따른 최적 Fine-tuning 범위(Layer Freezing Strategy)를 실험합니다.

클래스당 Train 이미지 수 {10, 20, 40} × 전략 {linear_probe, partial, full} × 시드 {0, 1, 2}
= 27회 학습. 각 조합의 Test 정확도 평균과 Train-Validation 정확도 격차를 비교합니다.
시드마다 Train 이미지 추출도 달라지므로, 결과의 편차는 "어떤 이미지 40장을 뽑았는가"의 영향까지 포함합니다.

사용법:
    python experiment_freezing.py            # 약 10~15분 (Apple M 시리즈 GPU 기준)
    python experiment_freezing.py --plot-only
"""

import argparse
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from plot_style import use_korean_font
from utils import FIGURES, REPORTS, RESULTS, ROOT, Logger, load_json

SIZES = [10, 20, 40]
STRATEGIES = {"linear_probe": "Linear Probing (fc만)", "partial": "부분 미세 조정 (layer4+fc)",
              "full": "전체 미세 조정 (Full)"}
SEEDS = [0, 1, 2]


def name(s, n, seed):
    return f"freeze_{s}_n{n}_s{seed}"


def main():
    ap = argparse.ArgumentParser(description="데이터 크기 × Layer Freezing 전략 실험")
    ap.add_argument("--plot-only", action="store_true", help="학습 없이 저장된 결과로 그래프만 다시 그림")
    args = ap.parse_args()
    use_korean_font()

    if not args.plot_only:
        for n in SIZES:
            for s in STRATEGIES:
                for seed in SEEDS:
                    nm = name(s, n, seed)
                    print(f"학습: {nm}", flush=True)
                    subprocess.run([sys.executable, str(ROOT / "train_transfer.py"), "--strategy", s, "--n-train", str(n),
                                    "--seed", str(seed), "--name", nm], check=True, stdout=subprocess.DEVNULL)

    log = Logger(REPORTS / "experiment_freezing_log.txt")
    table = {}
    log("| 클래스당 Train | 전략 | Test 정확도 (평균 ± 표준편차) | Train-Validation 격차 (%p) | 학습 파라미터 |")
    log("|---|---|---|---|---|")
    for n in SIZES:
        for s, label in STRATEGIES.items():
            rs = [load_json(RESULTS / f"tl_{name(s, n, seed)}.json") for seed in SEEDS]
            acc = np.array([r["test"]["acc"] for r in rs])
            gap = np.array([r["train"]["acc"] - r["validation"]["acc"] for r in rs])
            table[(n, s)] = (acc.mean(), acc.std(), gap.mean())
            log(f"| {n} | {label} | {acc.mean():.2f} ± {acc.std():.2f} | {gap.mean():.1f} | {rs[0]['trainable_params']:,} |")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for s, label in STRATEGIES.items():
        m = [table[(n, s)][0] for n in SIZES]
        sd = [table[(n, s)][1] for n in SIZES]
        g = [table[(n, s)][2] for n in SIZES]
        axes[0].errorbar(SIZES, m, yerr=sd, marker="o", capsize=4, label=label)
        axes[1].plot(SIZES, g, marker="o", label=label)
    axes[0].set_title("Test 정확도 (시드 3개 평균 ± 표준편차)")
    axes[0].set_ylabel("Test 정확도 (%)")
    axes[1].set_title("Train − Validation 정확도 격차 (클수록 High Variance)")
    axes[1].set_ylabel("격차 (%p)")
    for ax in axes:
        ax.set_xlabel("클래스당 Train 이미지 수")
        ax.set_xticks(SIZES)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("데이터 크기에 따른 Layer Freezing 전략 비교 (ResNet18, CIFAR-10 4개 클래스)")
    fig.tight_layout()
    fig.savefig(FIGURES / "tl_freezing_vs_datasize.png", dpi=150)
    plt.close(fig)
    log("\n저장: figures/tl_freezing_vs_datasize.png")
    log.close()


if __name__ == "__main__":
    main()
