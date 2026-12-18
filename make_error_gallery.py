"""
make_error_gallery.py
=====================
[트랙 A · 오차 분석 2단계] 사람이 태깅을 마친 reports/error_analysis_table.csv로 통계와 갤러리를 만듭니다.

태그 카테고리 (미션 권장 체계, 이 5개 중 하나를 그대로 적습니다):
    데이터 품질   | 어두운 조명, 흐림, 해상도 부족          → 데이터 증강
    배경/잡음     | 복잡한 배경, 객체 가림, 일부만 보임       → 배경 제거/증강
    클래스 유사성 | 유사 품종, 형태적 유사성                  → 특징 학습 강화
    라벨 오류     | 원본 데이터 라벨링 오류 의심              → 데이터 정제
    모델 한계     | 신뢰도는 높으나 잘못 예측, 변별력 부족    → 모델 구조 변경

생성 파일:
    figures/error_gallery.png        태그별로 묶은 오분류 이미지 갤러리
    figures/error_tag_stats.png      태그별 건수 막대그래프
    reports/error_analysis_stats.md  태그별 건수·비율·평균 신뢰도, 혼동 방향별 건수

사용법:
    python make_error_gallery.py --name full
"""

import argparse
import csv
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from plot_style import use_korean_font
from utils import FIGURES, REPORTS, ROOT

TABLE = REPORTS / "error_analysis_table.csv"
TAGS = {
    "데이터 품질": "데이터 증강 (밝기·대비 변화)",
    "배경/잡음": "배경 제거/증강 (무작위 자르기)",
    "클래스 유사성": "특징 학습 강화 (더 많은 층 미세 조정)",
    "라벨 오류": "데이터 정제",
    "모델 한계": "모델 구조 변경",
}
MIN_TAGGED = 30
# 자유 서술한 '세부 원인'을 공통 주제로 묶어 셉니다 (한 행이 여러 주제에 해당할 수 있음).
THEMES = {
    "일부만 보임 (얼굴·머리만, 클로즈업)": ["일부", "머리만", "얼굴만", "클로즈업", "얼굴이 안", "뒷모습"],
    "복잡하거나 화려한 배경": ["배경"],
    "가림 (철창·울타리·사람 탑승 등)": ["가림", "가려", "탑승", "묻힘"],
    "흐림·저해상도·작은 객체": ["흐림", "저해상도", "작은", "작지만"],
    "어두운 조명·어두운 털": ["어두운"],
    "색 왜곡·흑백·낮은 대비": ["색조", "흑백", "대비", "바램"],
    "위장 (배경과 비슷한 색)": ["위장"],
    "귀·체형·자세가 다른 클래스와 비슷": ["귀", "체형", "자세", "몸통", "소형견"],
    "선명한데 틀림 (사람은 쉽게 구분)": ["선명", "쉽게 구분"],
}


def main():
    ap = argparse.ArgumentParser(description="오차 분석 통계 및 갤러리 생성")
    ap.add_argument("--name", default="full", help="오분류 이미지 폴더 errors/<name>/")
    ap.add_argument("--per-tag", type=int, default=8, help="갤러리에 태그당 보여줄 이미지 수")
    args = ap.parse_args()
    use_korean_font()

    with open(TABLE, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    tagged = [r for r in rows if r["태그 카테고리"].strip()]
    bad = [r for r in tagged if r["태그 카테고리"].strip() not in TAGS]
    if bad:
        raise SystemExit(f"알 수 없는 태그: {sorted({r['태그 카테고리'] for r in bad})}. 사용 가능: {list(TAGS)}")
    if len(tagged) < MIN_TAGGED:
        raise SystemExit(f"태깅된 행이 {len(tagged)}개입니다. 미션 기준은 최소 {MIN_TAGGED}개입니다. "
                         f"{TABLE.name}의 '태그 카테고리' 열을 먼저 채워 주세요.")

    n = len(tagged)
    cnt = Counter(r["태그 카테고리"].strip() for r in tagged)
    lines = [f"# 오차 분석 통계 (자동 생성: `python make_error_gallery.py`)", "",
             f"태깅한 오분류 이미지: **{n}장**", "",
             "| 태그 카테고리 | 건수 | 비율 | 평균 신뢰도 | 개선 방향 |", "|---|---|---|---|---|"]
    for tag, c in cnt.most_common():
        confs = [float(r["신뢰도"]) for r in tagged if r["태그 카테고리"].strip() == tag]
        lines.append(f"| {tag} | {c} | {c / n * 100:.1f}% | {np.mean(confs):.2f} | {TAGS[tag]} |")

    lines += ["", "## 세부 원인 주제별 건수 (한 이미지가 여러 주제에 해당할 수 있음)", "",
              "| 세부 원인 주제 | 건수 | 비율 |", "|---|---|---|"]
    theme_cnt = Counter()
    for r in tagged:
        d = r["세부 원인"]
        for theme, keys in THEMES.items():
            if any(k in d for k in keys):
                theme_cnt[theme] += 1
    for theme, c in theme_cnt.most_common():
        lines.append(f"| {theme} | {c} | {c / n * 100:.1f}% |")

    lines += ["", "## 혼동 방향(실제 → 예측)별 건수", "", "| 실제 → 예측 | 건수 | 가장 많은 태그 |", "|---|---|---|"]
    for pair, c in Counter(r["실제/예측"] for r in tagged).most_common():
        top = Counter(r["태그 카테고리"] for r in tagged if r["실제/예측"] == pair).most_common(1)[0][0]
        lines.append(f"| {pair} | {c} | {top} |")
    (REPORTS / "error_analysis_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # 태그별 건수 막대그래프
    fig, ax = plt.subplots(figsize=(7, 4))
    tags = [t for t, _ in cnt.most_common()]
    bars = ax.bar(tags, [cnt[t] for t in tags], color="#1f77b4")
    ax.bar_label(bars, labels=[f"{cnt[t]} ({cnt[t] / n * 100:.0f}%)" for t in tags])
    ax.set_ylabel("건수")
    ax.set_title(f"오분류 원인 태그 분포 (n={n})")
    fig.tight_layout()
    fig.savefig(FIGURES / "error_tag_stats.png", dpi=150)
    plt.close(fig)

    # 태그별 갤러리
    k = args.per_tag
    fig, axes = plt.subplots(len(tags), k, figsize=(k * 1.7, len(tags) * 2.1), squeeze=False)
    for i, tag in enumerate(tags):
        items = [r for r in tagged if r["태그 카테고리"].strip() == tag][:k]
        for j in range(k):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < len(items):
                r = items[j]
                ax.imshow(Image.open(ROOT / "errors" / args.name / r["파일명"]))
                detail = r["세부 원인"].strip()
                ax.set_title(f"{r['실제/예측']} ({r['신뢰도']})" + (f"\n{detail}" if detail else ""), fontsize=7)
        axes[i, 0].set_ylabel(f"{tag}\n({cnt[tag]}건)", fontsize=10, rotation=0, ha="right", va="center")
    fig.suptitle("오분류 이미지 갤러리 — 태그별 그룹 (실제 → 예측, 신뢰도)")
    fig.tight_layout()
    fig.savefig(FIGURES / "error_gallery.png", dpi=130)
    plt.close(fig)
    print("\n저장: figures/error_gallery.png, figures/error_tag_stats.png, reports/error_analysis_stats.md")


if __name__ == "__main__":
    main()
