"""Загрузка данных для обучения и оценки.

Использование (в Colab):
    from nutdata import make_loaders, CLASSES
    loaders = make_loaders("splits.csv", "/content/Datasets",
                           "metadata.csv", "/content/test_set")
    for x, y in loaders["train"]: ...
"""
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

# фиксированный порядок классов: индекс класса = позиция в списке
CLASSES = ["almond", "cashew", "fig", "hazelnut", "peanut", "pistachio", "raisin", "walnut"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# среднее и std ImageNet: нужны для предобученной ResNet-18, для CNN с нуля тоже подходят
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class NutDataset(Dataset):
    """Картинки из таблицы df: колонка path (относительно root) и колонка class."""
    def __init__(self, df, root, transform, bg=None):
        self.rel = list(df["path"])                      # путь относительно root, по нему ищем маску
        self.paths = [Path(root) / p for p in self.rel]
        self.labels = [CLASS_TO_IDX[c] for c in df["class"]]
        self.transform = transform
        self.bg = bg                                      # BackgroundRandomizer или None           

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.bg is not None:
            img = self.bg(img, self.rel[i])               # E1: замена фона до обычных аугментаций
        return self.transform(img), self.labels[i]


def build_transforms(train, size=224):
    """train=True: случайные искажения (аугментация); train=False: детерминированно."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.5, 1.0)),   # случайный кусок 50-100% площади
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),                         # у ореха на столе нет "верха"
            transforms.RandomRotation(20),
            # яркость, контраст, насыщенность. Оттенок (hue) не трогаем: цвет - признак класса
            # (тёмный/светлый изюм, зелёная фисташка), и hue - самая медленная операция здесь
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize(size),            # короткая сторона -> 224
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_test_table(metadata_csv, test_root):
    """metadata.csv хранит только имя файла; находим его в подпапках test_set."""
    meta = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False)
    found = {p.name: p.relative_to(test_root).as_posix() for p in Path(test_root).glob("*/*.jpg")}
    missing = set(meta["file"]) - set(found)
    assert not missing, f"{len(missing)} test files not found, e.g. {sorted(missing)[:3]}"
    meta["path"] = meta["file"].map(found)
    return meta


def balanced_sampler(labels):
    """Каждой картинке вес 1 / (число картинок её класса): в среднем классы
    попадают в батчи поровну, хотя фундука в 11 раз больше, чем грецкого ореха."""
    labels = torch.tensor(labels)
    counts = torch.bincount(labels, minlength=len(CLASSES)).float()
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)


def make_loaders(splits_csv, data_root, metadata_csv=None, test_root=None,
                 batch_size=64, num_workers=None, balanced=True, size=224, seed=42, bg=None):
    if num_workers is None:
        num_workers = os.cpu_count()                     # в Colab обычно 2; столько процессов готовят батчи
    common = dict(num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0)    # не перезапускать процессы в каждой эпохе
    splits = pd.read_csv(splits_csv, keep_default_na=False)
    splits = splits[splits["split"] != "purged"]          # выброшенные соседи границы не используем

    train_ds = NutDataset(splits[splits["split"] == "train"], data_root, build_transforms(True, size), bg=bg)
    val_ds = NutDataset(splits[splits["split"] == "val"], data_root, build_transforms(False, size))

    g = torch.Generator().manual_seed(seed)              # воспроизводимый порядок батчей
    if balanced:
        train_loader = DataLoader(train_ds, batch_size, sampler=balanced_sampler(train_ds.labels),
                                  generator=g, **common)
    else:
        train_loader = DataLoader(train_ds, batch_size, shuffle=True, generator=g, **common)
    loaders = {
        "train": train_loader,
        "val": DataLoader(val_ds, batch_size, shuffle=False, **common),
    }
    if metadata_csv is not None:
        test_df = load_test_table(metadata_csv, test_root)
        test_ds = NutDataset(test_df, test_root, build_transforms(False, size))
        loaders["test"] = DataLoader(test_ds, batch_size, shuffle=False, **common)
        loaders["test_table"] = test_df                    # метаданные для разбора по условиям (E3)
    return loaders
