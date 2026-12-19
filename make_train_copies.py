"""Уменьшенные копии обучающих картинок для Colab + zip-архив.

Запуск из корня репозитория (после make_splits.py):  python make_train_copies.py
Читает splits.csv, берёт картинки из ../Datasets, пишет копии в ../train_320/
с теми же относительными путями и упаковывает их в ../train_320.zip.
Оригиналы не меняются. Копии и архив в репозиторий не попадают (они вне его папки).
"""
from pathlib import Path
import zipfile

import pandas as pd
from PIL import Image

SRC = Path("../Datasets")
DST = Path("../train_320")
ZIP = Path("../train_320.zip")
MAX_SIDE = 320          # модель смотрит на 224x224; 320 оставляет запас для случайных кропов


def main():
    df = pd.read_csv("splits.csv", keep_default_na=False)
    df = df[df["split"] != "purged"]                 # выброшенные кадры не нужны
    for i, rel in enumerate(df["path"]):
        dst = DST / rel
        if dst.exists():                             # повторный запуск продолжит с места остановки
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(SRC / rel) as im:
            im = im.convert("RGB")
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)   # только уменьшает, не увеличивает
            im.save(dst, "JPEG", quality=90)            # все исходники - .jpg, имя файла не меняется
        if i % 2000 == 0:
            print(f"resized {i}/{len(df)}")

    # ZIP_STORED: JPEG уже сжат, повторное сжатие почти ничего не даёт, а распаковка быстрее
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_STORED) as z:
        for rel in df["path"]:
            z.write(DST / rel, arcname=rel)          # внутри архива те же пути, что в splits.csv
    print(f"{len(df)} files -> {ZIP} ({ZIP.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
