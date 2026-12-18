"""
extract_errors.py
=================
[트랙 A · 오차 분석 1단계] 학습된 모델이 Test에서 틀린 이미지를 뽑아 사람이 태깅할 준비를 합니다.

하는 일:
    1. reports/results/tl_<name>.json의 Test 예측에서 오분류 이미지를 모두 찾습니다.
    2. 오분류 이미지를 errors/<name>/ 폴더에 원본 크기(32x32) PNG로 저장합니다.
    3. 그중 --n-tag 장(기본 60장)을 무작위로 골라 태깅용 표 reports/error_analysis_table.csv를 만듭니다.
       '태그 카테고리'와 '세부 원인' 열은 비어 있습니다. ← 사람이 이미지를 직접 보고 채워야 합니다.
    4. 태깅할 이미지를 번호와 함께 한 장에 모은 figures/error_contact_sheet.png와 혼동 행렬을 저장합니다.

이미 태깅한 CSV가 있으면 덮어쓰지 않습니다 (--force로 강제).

사용법:
    python extract_errors.py --name full
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import datasets

from plot_style import use_korean_font
from transfer.data import CLASSES, CLASSES_KO, DATA_DIR, test_filename
from utils import FIGURES, REPORTS, RESULTS, ROOT, Logger, load_json

TABLE = REPORTS / "error_analysis_table.csv"
COLUMNS = ["번호", "파일명", "실제", "예측", "실제/예측", "신뢰도", "태그 카테고리", "세부 원인", "메모"]


def main():
    ap = argparse.ArgumentParser(description="오분류 이미지 추출 및 태깅 표 생성")
    ap.add_argument("--name", default="full", help="train_transfer.py의 결과 이름")
    ap.add_argument("--n-tag", type=int, default=60, help="태깅할 오분류 이미지 수 (미션 최소 30)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="태깅된 CSV가 있어도 새로 만듦")
    args = ap.parse_args()
    use_korean_font()
    log = Logger(REPORTS / "extract_errors_log.txt")

    r = load_json(RESULTS / f"tl_{args.name}.json")["test_predictions"]
    idx, y, p, conf = (np.array(r[k]) for k in ("cifar_index", "label", "pred", "confidence"))
    wrong = np.where(y != p)[0]
    log(f"모델 {args.name}: Test {len(y)}장 중 오분류 {len(wrong)}장 (정확도 {100 - len(wrong) / len(y) * 100:.2f}%)")

    test_base = datasets.CIFAR10(DATA_DIR, train=False, download=True)
    out_dir = ROOT / "errors" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in wrong:
        Image.fromarray(test_base.data[idx[k]]).save(out_dir / test_filename(idx[k]))
    log(f"오분류 이미지 저장: errors/{args.name}/ ({len(wrong)}장)")

    # 혼동 행렬
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    names = [CLASSES_KO[c] for c in CLASSES]
    log("\n혼동 행렬 (행=실제, 열=예측)")
    log("        " + "".join(f"{n:>8}" for n in names))
    for i, n in enumerate(names):
        log(f"{n:>6}  " + "".join(f"{v:>8}" for v in cm[i]))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("예측")
    ax.set_ylabel("실제")
    ax.set_title(f"Test 혼동 행렬 — {args.name}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"tl_confusion_{args.name}.png", dpi=150)
    plt.close(fig)

    if TABLE.exists() and not args.force:
        with open(TABLE, encoding="utf-8-sig") as f:
            existing = list(csv.DictReader(f))
        n_tagged = sum(1 for row in existing if row["태그 카테고리"].strip())
        log(f"\n기존 태깅표 유지: reports/{TABLE.name} ({len(existing)}행, 태깅 완료 {n_tagged}행). "
            f"같은 시드({args.seed})로 처음 만들 때 무작위 추출한 표이며, 덮어쓰지 않습니다. (새로 만들려면 --force)")
        log.close()
        return

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(wrong, size=min(args.n_tag, len(wrong)), replace=False)
    chosen = chosen[np.argsort(-conf[chosen])]          # 신뢰도 높은 순으로 정렬
    with open(TABLE, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: 엑셀에서 한글이 깨지지 않음
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for n, k in enumerate(chosen, 1):
            a, b = CLASSES_KO[CLASSES[y[k]]], CLASSES_KO[CLASSES[p[k]]]
            w.writerow([n, test_filename(idx[k]), a, b, f"{a} → {b}", f"{conf[k]:.2f}", "", "", ""])
    log(f"\n태깅용 표 생성: reports/{TABLE.name} ({len(chosen)}행, 태그 열은 비어 있음)")

    # 태깅용 contact sheet
    cols = 10
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
    for ax in axes.flat:
        ax.axis("off")
    for n, (ax, k) in enumerate(zip(axes.flat, chosen), 1):
        ax.imshow(test_base.data[idx[k]])
        ax.set_title(f"#{n} {CLASSES_KO[CLASSES[y[k]]]}→{CLASSES_KO[CLASSES[p[k]]]}\n{conf[k]:.2f}", fontsize=8)
    fig.suptitle("태깅 대상 오분류 이미지 (번호 = error_analysis_table.csv의 번호, 실제→예측, 신뢰도)")
    fig.tight_layout()
    fig.savefig(FIGURES / "error_contact_sheet.png", dpi=120)
    plt.close(fig)
    log("태깅용 이미지 모음: figures/error_contact_sheet.png")
    log.close()


if __name__ == "__main__":
    main()
