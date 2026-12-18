"""
transfer/models.py
==================
ImageNet 사전학습 ResNet18에 Layer Freezing 전략 3가지를 적용합니다.

    linear_probe : 백본 전체 동결, 마지막 분류기(fc)만 학습        학습 파라미터 약 2천 개
    partial      : 마지막 블록(layer4) + fc만 학습                  약 840만 개
    full         : 모든 층 미세 조정(Fine-tuning)                    약 1,120만 개
    scratch      : 사전학습 없이 무작위 초기화에서 전체 학습 (직접 학습 vs 사전학습 비교용)

데이터가 적을수록 학습 파라미터가 많은 전략은 과적합(High Variance) 위험이 커집니다.
"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class FrozenBNResNet(nn.Module):
    """동결한 층의 BatchNorm 통계가 학습 중에 바뀌지 않도록 train() 호출 시 다시 eval로 돌립니다."""

    def __init__(self, net, frozen_modules):
        super().__init__()
        self.net = net
        self.frozen = frozen_modules

    def train(self, mode=True):
        super().train(mode)
        for m in self.frozen:
            m.eval()
        return self

    def forward(self, x):
        return self.net(x)


def build_model(n_classes, strategy="full", dropout=0.0):
    weights = None if strategy == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=weights)
    head = nn.Linear(net.fc.in_features, n_classes)
    net.fc = nn.Sequential(nn.Dropout(dropout), head) if dropout > 0 else head

    blocks = [net.conv1, net.bn1, net.layer1, net.layer2, net.layer3, net.layer4]
    if strategy == "linear_probe":
        frozen = blocks
    elif strategy == "partial":
        frozen = blocks[:-1]
    else:   # full, scratch
        frozen = []
    for m in frozen:
        for p in m.parameters():
            p.requires_grad = False
    return FrozenBNResNet(net, frozen)


def param_groups(model, lr_head, lr_backbone):
    """분류기는 큰 학습률, 사전학습된 백본은 작은 학습률 (사전학습 특징을 크게 망가뜨리지 않기 위해)."""
    head, backbone = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if ".fc." in name or name.endswith("fc.weight") or name.endswith("fc.bias") else backbone).append(p)
    groups = [{"params": head, "lr": lr_head}]
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone})
    return groups


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
