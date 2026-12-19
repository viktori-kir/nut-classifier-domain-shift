"""Маски объектов для E1 (рандомизация фона): какие пиксели - орех, какие - фон.

Запуск из корня репозитория (после make_train_copies.py):
    pip install "rembg[cpu]"
    python make_masks.py                 # все train-картинки; можно прервать и запустить снова
    python make_masks.py --preview 6     # коллаж для проверки глазами: по 6 случайных на источник

Берёт уменьшенные копии из ../train_320/, пишет маски в ../masks_320/ (тот же путь, .png)
и долю пикселей объекта в ../masks_320/mask_stats.csv. Только train: val и тест не трогаем.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SRC = Path("../train_320")
DST = Path("../masks_320")
MODEL = "u2net"   # модель удаления фона (U^2-Net); первый запуск скачивает её (~170 МБ)


def mask_path(rel):
    return (DST / rel).with_suffix(".png")


def make_masks(paths):
    from rembg import new_session, remove          # импорт здесь: для --preview rembg не нужен
    session = new_session(MODEL)
    todo = [p for p in paths if not mask_path(p).exists()]   # повторный запуск продолжит с места остановки
    print(f"{len(paths) - len(todo)} masks exist, {len(todo)} to do")
    t0 = time.time()
    for i, rel in enumerate(todo, 1):
        with Image.open(SRC / rel) as im:
            mask = remove(im.convert("RGB"), session=session, only_mask=True)   # 'L': 0 фон ... 255 объект
        out = mask_path(rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        mask.save(out)
        if i % 500 == 0 or i == len(todo):
            per = (time.time() - t0) / i
            print(f"{i}/{len(todo)}  {per:.2f} s/img  ~{per * (len(todo) - i) / 60:.0f} min left")


def write_stats(paths):
    """Доля пикселей объекта: почти 0 или почти 1 - признак плохой маски."""
    rows = []
    for rel in paths:
        m = np.asarray(Image.open(mask_path(rel)), dtype=np.float32) / 255
        rows.append({"path": rel, "fg_fraction": round(float(m.mean()), 4)})
    stats = pd.DataFrame(rows)
    stats.to_csv(DST / "mask_stats.csv", index=False)
    print(stats["fg_fraction"].describe().round(3).to_string())
    print("suspicious (<1% or >90% object):", ((stats.fg_fraction < 0.01) | (stats.fg_fraction > 0.9)).sum())


def preview(df, n, out="../masks_preview.jpg"):
    """Коллаж: сверху оригинал, снизу объект на голубом фоне. По n случайных картинок на источник."""
    sample = df.groupby("source", group_keys=False).apply(lambda g: g.sample(min(n, len(g)), random_state=0))
    w = 160
    sheet = Image.new("RGB", (len(sample) * w, 2 * w), "white")
    for k, rel in enumerate(sample["path"]):
        with Image.open(SRC / rel) as im, Image.open(mask_path(rel)) as m:
            im = im.convert("RGB")
            comp = Image.composite(im, Image.new("RGB", im.size, (40, 160, 220)), m)
            for row, pic in enumerate((im, comp)):
                pic = pic.copy()
                pic.thumbnail((w, w))
                sheet.paste(pic, (k * w, row * w))
    sheet.save(out, quality=85)
    print("preview ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()
    df = pd.read_csv("splits.csv", keep_default_na=False)
    df = df[df["split"] == "train"]
    if args.preview:
        preview(df, args.preview)
        return
    make_masks(df["path"].tolist())
    write_stats(df["path"].tolist())


if __name__ == "__main__":
    main()
