"""Обучение одной модели с одним seed. Тестовый набор здесь НЕ используется.

Пример (в Colab):
    !python train.py --model cnn --seed 0 --out /content/drive/MyDrive/DL_final/runs
    !python train.py --model resnet18 --seed 0 --out /content/drive/MyDrive/DL_final/runs

Результаты в OUT/<model>_s<seed>/:
    log.csv        метрики по эпохам
    best.pt        веса лучшей по val macro-F1 эпохи
    last.pt        состояние после последней эпохи (для --resume, если Colab отключился)
    val_logits.npy, val_labels.npy   выходы лучшей модели на val (для калибровки, H3)
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from models import build_model
from nutdata import CLASSES, make_loaders


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=None, help="по умолчанию: cnn 1e-3, resnet18 3e-4")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=5, help="ранняя остановка: эпох без улучшения val macro-F1")
    p.add_argument("--no-balanced", action="store_true", help="обычное перемешивание вместо балансировки классов")
    p.add_argument("--no-pretrained", action="store_true", help="ResNet-18 со случайными весами")
    p.add_argument("--splits", default="splits.csv")
    p.add_argument("--data-root", default="/content/Datasets")
    p.add_argument("--out", default="runs")
    p.add_argument("--resume", action="store_true", help="продолжить с last.pt")
    p.add_argument("--bg-random", action="store_true", help="E1: замена фона у train-картинок")
    p.add_argument("--mask-root", default="/content/masks_320")
    p.add_argument("--bg-root", default="/content/dtd_320")
    return p.parse_args()


def set_seed(seed):
    """Один seed для Python, numpy и torch: веса, порядок батчей и аугментации повторяются."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    """Один проход по loader. С optimizer - обучение, без него - оценка.
    Возвращает средний loss, логиты и правильные метки."""
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, all_logits, all_labels = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # autocast: часть вычислений в float16 - на T4 примерно вдвое быстрее
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()     # scaler защищает маленькие градиенты float16 от обнуления
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(y)
            all_logits.append(logits.float().detach().cpu())
            all_labels.append(y.cpu())
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    return total_loss / len(labels), logits, labels


def metrics(logits, labels):
    pred = logits.argmax(1).numpy()
    y = labels.numpy()
    return {"acc": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(CLASSES))))}


def main():
    args = parse_args()
    lr = args.lr or (1e-3 if args.model == "cnn" else 3e-4)
    run_dir = Path(args.out) / f"{args.model}_s{args.seed}{'_bg' if args.bg_random else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed)
    bg = None
    if args.bg_random:
        from bg_augment import BackgroundRandomizer
        bg = BackgroundRandomizer(args.mask_root, args.bg_root)
    loaders = make_loaders(args.splits, args.data_root, batch_size=args.batch_size,
                           balanced=not args.no_balanced, seed=args.seed, bg=bg)

    model = build_model(args.model, len(CLASSES), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)   # lr плавно падает до 0
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start_epoch, best_f1, bad_epochs = 0, -1.0, 0
    if args.resume and (run_dir / "last.pt").exists():
        state = torch.load(run_dir / "last.pt", map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_f1, bad_epochs = state["epoch"] + 1, state["best_f1"], state["bad_epochs"]
        print(f"resumed from epoch {state['epoch']}")
    else:
        with open(run_dir / "config.json", "w") as f:
            json.dump({**vars(args), "lr": lr, "classes": CLASSES}, f, indent=2)

    log_path = run_dir / "log.csv"
    fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr", "seconds"]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)



    for epoch in range(start_epoch, args.epochs):
        t = time.time()
        tr_loss, tr_logits, tr_labels = run_epoch(model, loaders["train"], device, optimizer, scaler)
        va_loss, va_logits, va_labels = run_epoch(model, loaders["val"], device)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        tr, va = metrics(tr_logits, tr_labels), metrics(va_logits, va_labels)
        row = [epoch, tr_loss, tr["acc"], va_loss, va["acc"], va["macro_f1"], current_lr, time.time() - t]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"ep {epoch:2d} | train loss {tr_loss:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va_loss:.3f} acc {va['acc']:.3f} F1 {va['macro_f1']:.3f} | {row[-1]:.0f}s")

        if va["macro_f1"] > best_f1:                      # модель выбираем только по val
            best_f1, bad_epochs = va["macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": best_f1,
                        "model_name": args.model, "classes": CLASSES}, run_dir / "best.pt")
            np.save(run_dir / "val_logits.npy", va_logits.numpy())
            np.save(run_dir / "val_labels.npy", va_labels.numpy())
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_f1": best_f1, "bad_epochs": bad_epochs}, run_dir / "last.pt")
        if bad_epochs >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break

    print(f"best val macro-F1 {best_f1:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
