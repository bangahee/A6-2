"""
transfer/data.py
================
CIFAR-10에서 형태가 비슷한 동물 4개 클래스만 골라 Few-shot 데이터셋을 만듭니다.

    클래스     : 고양이(cat), 개(dog), 사슴(deer), 말(horse)   ← 서로 헷갈리기 쉬운 네발 동물
    Train      : 클래스당 40장 (CIFAR 학습 세트에서 무작위 추출)   ← 미션 기준 "클래스당 50장 미만"
    Validation : 클래스당 40장 (Train과 겹치지 않게 CIFAR 학습 세트에서 추출)
    Test       : CIFAR 테스트 세트의 해당 클래스 전부 (클래스당 1,000장, 총 4,000장)

CIFAR-10 원본(약 170 MB)은 첫 실행 시 datasets/ 폴더에 다운로드되며 커밋하지 않습니다.
전체 데이터 중 필요한 클래스·장수만 인덱스로 골라 쓰는 것은 미션의 "필요한 클래스만 선별" 전략과 같습니다.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
CLASSES = ["cat", "deer", "dog", "horse"]
CLASSES_KO = {"cat": "고양이", "deer": "사슴", "dog": "개", "horse": "말"}
CIFAR_IDS = {"cat": 3, "deer": 4, "dog": 5, "horse": 7}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG_SIZE = 224   # ImageNet 사전학습 모델의 입력 크기에 맞춰 32x32 이미지를 확대


def build_transforms(aug="basic"):
    """
    aug="basic"  : 좌우 반전만 (기본)
    aug="color"  : + 밝기/대비/채도 변화   → '데이터 품질(어두운 조명 등)' 오류 대응
    aug="crop"   : + 무작위 확대 자르기    → '배경/잡음, 일부만 보임' 오류 대응
    aug="strong" : color + crop + 회전
    """
    base = [transforms.Resize(IMG_SIZE, antialias=True)]
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    color = transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
    crop = transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), antialias=True)
    flip = transforms.RandomHorizontalFlip()
    train = {
        "basic": base + [flip],
        "color": base + [flip, color],
        "crop": [crop, flip],
        "strong": [crop, flip, color, transforms.RandomRotation(10)],
    }[aug]
    return transforms.Compose(train + norm), transforms.Compose(base + norm)


class Subset(Dataset):
    """CIFAR 원본에서 고른 인덱스만 노출하고, 라벨을 0~3으로 다시 매깁니다."""

    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, np.asarray(indices), transform
        remap = {CIFAR_IDS[c]: i for i, c in enumerate(CLASSES)}
        self.labels = np.array([remap[base.targets[i]] for i in self.indices])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        img = self.base.data[self.indices[k]]                     # (32, 32, 3) uint8
        from PIL import Image
        return self.transform(Image.fromarray(img)), int(self.labels[k])

    def raw_image(self, k):
        return self.base.data[self.indices[k]]


def make_splits(n_train=40, n_valid=40, seed=0, aug="basic"):
    tf_train, tf_eval = build_transforms(aug)
    train_base = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    test_base = datasets.CIFAR10(DATA_DIR, train=False, download=True)
    rng = np.random.default_rng(seed)
    targets = np.array(train_base.targets)
    tr_idx, va_idx = [], []
    for c in CLASSES:
        pool = rng.permutation(np.where(targets == CIFAR_IDS[c])[0])
        tr_idx += pool[:n_train].tolist()
        va_idx += pool[n_train:n_train + n_valid].tolist()   # Train과 겹치지 않음
    test_targets = np.array(test_base.targets)
    te_idx = np.where(np.isin(test_targets, [CIFAR_IDS[c] for c in CLASSES]))[0]
    return {
        "train": Subset(train_base, tr_idx, tf_train),
        "train_eval": Subset(train_base, tr_idx, tf_eval),   # Train Loss를 증강 없이 측정할 때 사용
        "validation": Subset(train_base, va_idx, tf_eval),
        "test": Subset(test_base, te_idx, tf_eval),
    }


def test_filename(cifar_index):
    return f"test_{cifar_index:05d}.png"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
