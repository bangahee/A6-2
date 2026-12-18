"""
train_transfer.py
=================
[트랙 A] Few-shot 전이 학습: CIFAR-10 4개 클래스(고양이/사슴/개/말), 클래스당 Train 40장.

모델   : ImageNet 사전학습 ResNet18 (32x32 → 224x224로 확대 입력)
전략   : --strategy linear_probe | partial | full | scratch   (transfer/models.py 참고)
손실   : 교차 엔트로피, 최적화: AdamW (분류기 lr 1e-3, 백본 lr 1e-4)
학습   : Validation Loss 기준 Early Stopping, 최적 Epoch의 가중치로 Test 평가
기록   : Epoch별 Train/Validation Loss·정확도, Test 전체 예측(정답·예측·신뢰도) → extract_errors.py가 사용

사용법:
    python train_transfer.py --strategy linear_probe
    python train_transfer.py --strategy full
    python train_transfer.py --strategy full --aug color --name full_color      # 오차 분석 후 개선 실험
"""

import argparse
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from plot_style import use_korean_font
from transfer.data import CLASSES, make_splits, pick_device
from transfer.models import build_model, count_trainable, param_groups
from utils import FIGURES, REPORTS, RESULTS, Logger, save_json, set_seed


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total, correct, loss_sum, probs, labels = 0, 0, 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += loss_fn(logits, y).item()
        p = torch.softmax(logits, dim=1)
        correct += (p.argmax(1) == y).sum().item()
        total += len(y)
        probs.append(p.cpu())
        labels.append(y.cpu())
    return loss_sum / total, correct / total * 100, torch.cat(probs).numpy(), torch.cat(labels).numpy()


def plot_curves(hist, best_epoch, title, path):
    use_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    for ax, key, ylabel in ((axes[0], "loss", "Cross-Entropy Loss"), (axes[1], "acc", "정확도 (%)")):
        ax.plot(ep, hist[f"train_{key}"], label=f"Train")
        ax.plot(ep, hist[f"validation_{key}"], label=f"Validation")
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"최적 Epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Train/Validation Loss")
    axes[1].set_title("Train/Validation 정확도")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Few-shot 전이 학습 (ResNet18)")
    ap.add_argument("--name", default=None, help="결과 파일 이름 (기본: <strategy> 또는 <strategy>_<aug>)")
    ap.add_argument("--strategy", default="full", choices=["linear_probe", "partial", "full", "scratch"])
    ap.add_argument("--aug", default="basic", choices=["basic", "color", "crop", "strong"])
    ap.add_argument("--n-train", type=int, default=40, help="클래스당 Train 이미지 수 (50 미만)")
    ap.add_argument("--n-validation", type=int, default=40, help="클래스당 Validation 이미지 수")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0, help="데이터 추출·가중치·셔플 시드 (기본값 0)")
    args = ap.parse_args()
    assert args.n_train < 50, "미션 조건: 클래스당 50장 미만"
    name = args.name or (args.strategy if args.aug == "basic" else f"{args.strategy}_{args.aug}")

    set_seed(args.seed)
    device = pick_device()
    log = Logger(REPORTS / f"tl_{name}_log.txt")
    log(f"설정: {vars(args)} | 장치: {device}")

    ds = make_splits(args.n_train, args.n_validation, args.seed, args.aug)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, generator=g)
    eval_loaders = {k: DataLoader(ds[k], batch_size=128) for k in ("train_eval", "validation", "test")}
    log(f"이미지 수: Train {len(ds['train'])} | Validation {len(ds['validation'])} | Test {len(ds['test'])}")

    model = build_model(len(CLASSES), args.strategy, args.dropout).to(device)
    lr_bb = args.lr_head if args.strategy == "scratch" else args.lr_backbone
    opt = torch.optim.AdamW(param_groups(model, args.lr_head, lr_bb), weight_decay=args.weight_decay)
    log(f"학습 파라미터 수: {count_trainable(model):,}")

    loss_fn = nn.CrossEntropyLoss()
    hist = {k: [] for k in ("train_loss", "validation_loss", "train_acc", "validation_acc")}
    best, best_state, best_epoch, wait = float("inf"), None, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        # Train Loss도 증강·Dropout 없이 측정해야 Validation과 공정하게 비교됨
        tr_loss, tr_acc, _, _ = evaluate(model, eval_loaders["train_eval"], device)
        va_loss, va_acc, _, _ = evaluate(model, eval_loaders["validation"], device)
        for k, v in zip(hist, (tr_loss, va_loss, tr_acc, va_acc)):
            hist[k].append(v)
        if va_loss < best - 1e-4:
            best, best_state, best_epoch, wait = va_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
        log(f"Epoch {epoch:2d} | Train Loss {tr_loss:.4f} Acc {tr_acc:5.1f}% | "
            f"Validation Loss {va_loss:.4f} Acc {va_acc:5.1f}%")
        if wait >= args.patience:
            log(f"Early Stopping: {epoch} Epoch (최적 Epoch {best_epoch})")
            break

    model.load_state_dict(best_state)
    out = {"name": name, "args": vars(args), "best_epoch": best_epoch, "history": hist,
           "trainable_params": count_trainable(model)}
    for split, key in (("train", "train_eval"), ("validation", "validation"), ("test", "test")):
        loss, acc, probs, labels = evaluate(model, eval_loaders[key], device)
        out[split] = {"loss": loss, "acc": acc}
        log(f"{split:<10} Loss {loss:.4f} | 정확도 {acc:.2f}%")
        if split == "test":
            out["test_predictions"] = {
                "cifar_index": ds["test"].indices.tolist(),
                "label": labels.tolist(),
                "pred": probs.argmax(1).tolist(),
                "confidence": probs.max(1).round(4).tolist(),
            }
    gap = out["train"]["acc"] - out["validation"]["acc"]
    log(f"Train-Validation 정확도 격차: {gap:.2f}%p | 소요 시간 {time.time() - t0:.0f}초")

    plot_curves(hist, best_epoch, f"전이 학습 — {name}", FIGURES / f"tl_curves_{name}.png")
    save_json(out, RESULTS / f"tl_{name}.json")
    log(f"저장: figures/tl_curves_{name}.png, reports/results/tl_{name}.json")
    log.close()


if __name__ == "__main__":
    main()
