"""
utils.py
========
두 트랙이 함께 쓰는 도우미: 시드 고정, 화면 출력과 로그 파일 저장을 동시에 하는 Logger.
"""

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"


def set_seed(seed):
    """random, NumPy, PyTorch의 난수를 모두 같은 시드로 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


class Logger:
    """print()처럼 쓰면 터미널과 로그 파일에 동시에 기록합니다."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")
        self(f"# 실행 시각: {datetime.now():%Y-%m-%d %H:%M:%S}")

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
