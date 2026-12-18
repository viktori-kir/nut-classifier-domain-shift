"""Модели: маленькая CNN с нуля и ResNet-18 (предобученная на ImageNet)."""
import torch.nn as nn
from torchvision import models


def conv_block(c_in, c_out):
    """Две свёртки 3x3 + BatchNorm + ReLU, затем MaxPool уменьшает картинку вдвое."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),   # bias не нужен: его роль играет BatchNorm
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """224x224 -> 4 блока (112, 56, 28, 14) -> среднее по пространству -> 8 классов."""

    def __init__(self, num_classes, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers.append(conv_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)          # global average pooling: (B, 256, 14, 14) -> (B, 256, 1, 1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def embed(self, x):
        """Признаки перед последним слоем (понадобятся для E2: probe по источнику)."""
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


class ResNet18(nn.Module):
    """ResNet-18 из torchvision, последний слой заменён на 8 классов."""

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(net.children())[:-1])   # всё, кроме последнего fc -> (B, 512, 1, 1)
        self.head = nn.Linear(net.fc.in_features, num_classes)      # 512 -> 8, обучается с нуля

    def embed(self, x):
        return self.backbone(x).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))


def build_model(name, num_classes, pretrained=True):
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        return ResNet18(num_classes, pretrained=pretrained)
    raise ValueError(f"unknown model: {name}")
