"""Один раз прогоняет лучшие модели на val и на тестовом наборе и сохраняет логиты.

Запускать ТОЛЬКО после того, как все модели обучены и все решения приняты по val.
Пример (в Colab):
    !python predict.py --runs /content/drive/MyDrive/DL_final/runs

Для каждой папки RUNS/<model>_s<seed>/ с best.pt пишет:
    val_logits.npy, val_labels.npy     (в порядке строк val из splits.csv)
    test_logits.npy, test_labels.npy   (в порядке строк metadata.csv)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from models import build_model
from nutdata import CLASSES, make_loaders
from train import run_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--splits", default="splits.csv")
    p.add_argument("--data-root", default="/content/Datasets")
    p.add_argument("--metadata", default="metadata.csv")
    p.add_argument("--test-root", default="test_set")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # balanced=False: порядок val и test фиксированный, без перемешивания и аугментации
    loaders = make_loaders(args.splits, args.data_root, args.metadata, args.test_root, balanced=False)

    for ckpt_path in sorted(Path(args.runs).glob("*/best.pt")):
        ckpt = torch.load(ckpt_path, map_location=device)
        model = build_model(ckpt["model_name"], len(CLASSES), pretrained=False).to(device)
        model.load_state_dict(ckpt["model"])           # веса берём из чекпоинта, ImageNet не нужен
        for split in ("val", "test"):
            _, logits, labels = run_epoch(model, loaders[split], device)
            np.save(ckpt_path.parent / f"{split}_logits.npy", logits.numpy())
            np.save(ckpt_path.parent / f"{split}_labels.npy", labels.numpy())
        print(f"{ckpt_path.parent.name}: done (best epoch {ckpt['epoch']}, val F1 {ckpt['val_macro_f1']:.4f})")


if __name__ == "__main__":
    main()
