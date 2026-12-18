"""Собирает manifest.csv: одна строка на каждую обучающую картинку.

Запуск из корня репозитория:  python build_manifest.py
Картинки не копируются, в CSV записываются только пути относительно ../Datasets.
"""
from pathlib import Path
from datetime import datetime
import re

import pandas as pd

DATA = Path("../Datasets")          # папка с датасетами лежит рядом с репозиторием
OUT = Path("manifest.csv")
IMG_EXT = {".jpg", ".jpeg", ".png"}


def images(folder):
    """Все картинки в папке (без подпапок), отсортированные по имени."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def row(path, cls, source, form, subtype, group, seq="", seq_pos=-1):
    """Одна строка манифеста.
    seq / seq_pos - для источников, где кадры идут потоком: имя последовательности
    и номер кадра в ней. По ним make_splits.py выбрасывает соседей границы train/val."""
    return {
        "path": path.relative_to(DATA).as_posix(),   # путь без C:\Users\...
        "class": cls,
        "source": source,
        "form": form,
        "subtype": subtype,
        "group_id": f"{source}_{group}",            # префикс источника: группы разных датасетов не совпадут
        "seq": seq,
        "seq_pos": seq_pos,
    }


# ---------- Dry Fruit: один объект снят серией кадров, серии не выровнены по номерам ----------
# Делим каждый подтип на 5 непрерывных кусков по 192 кадра. Объект может попасть на границу
# куска - такие кадры у границы train/val потом выбрасывает make_splits.py (PURGE).
def dry_fruit(chunk=192):
    root = DATA / "Dry Fruit Image Dataset"
    form = {"almond": "kernel", "cashew": "kernel", "raisin": "na", "fig": "na"}
    rows = []
    for sub in sorted(d for d in root.glob("*/*") if d.is_dir()):   # ALMOND/ALMOND_MAMRA
        cls = sub.parent.name.lower()                                 # ALMOND -> almond
        for p in images(sub):
            idx = int(re.search(r"_(\d+)$", p.stem).group(1))        # ALMOND_MAMRA_37 -> 37
            rows.append(row(p, cls, "dryfruit", form[cls], sub.name,
                            f"{sub.name}_{(idx - 1) // chunk}",       # 1..192 -> 0, 193..384 -> 1, ...
                            seq=sub.name, seq_pos=idx))
    return rows


# ---------- AllerNuts: каждый класс - один поток кадров одной партии орехов ----------
# Сортируем кадры по времени из имени файла и режем поток на 10 непрерывных кусков.
def timestamp(name):
    m = re.search(r"(\d{8}_\d{6})", name)                 # IMG_20231021_203450.jpg -> 20231021_203450
    if m is None:
        raise ValueError(f"no timestamp in {name}")
    return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")


def allernuts(n_chunks=10):
    root = DATA / "AllerNuts Dataset for Identifying Allergenic Nuts via Image Classification" / "Orginal Data"
    classes = {"Almond": ("almond", "kernel"), "Cashew": ("cashew", "kernel"),
               "Peanuts": ("peanut", "mixed"), "Pistachio": ("pistachio", "kernel")}
    rows = []
    for folder, (cls, form) in classes.items():
        paths = sorted(images(root / folder), key=lambda p: (timestamp(p.name), p.name))
        n = len(paths)
        for pos, p in enumerate(paths):
            chunk = pos * n_chunks // n                      # 0..9, куски примерно равного размера
            rows.append(row(p, cls, "allernuts", form, "", f"{cls}_{chunk}",
                            seq=f"allernuts_{cls}", seq_pos=pos))
    return rows


# ---------- Hazelnuts: группа = nut_id из nuts.csv (10 фото одного ореха) ----------
def hazelnuts():
    root = DATA / "nuts"
    meta = pd.read_csv(root / "nuts.csv")
    form = {"quality_nuts": "shell", "nuts_kernel": "kernel"}      # damaged_nuts не берём
    meta = meta[meta["nut_class_name"].isin(form)]
    rows = []
    for r in meta.itertuples():
        p = root / r.nut_class_name / r.nut_image_name
        rows.append(row(p, "hazelnut", "hazelnuts", form[r.nut_class_name],
                        r.nut_class_name, r.nut_id))
    return rows


# ---------- Pistachio (Koklu) и Walnut: на каждой картинке свой орех ----------
def one_per_image(root, cls, source, form):
    rows = []
    for sub in sorted(d for d in root.iterdir() if d.is_dir()):    # Kirmizi_Pistachio, Chandler, ...
        for p in images(sub):
            rows.append(row(p, cls, source, form, sub.name, f"{sub.name}_{p.stem}"))
    return rows


def main():
    rows = (dry_fruit()
            + allernuts()
            + hazelnuts()
            + one_per_image(DATA / "Pistachio_Image_Dataset" / "Pistachio_Image_Dataset",
                            "pistachio", "koklu", "shell")
            + one_per_image(DATA / "Walnut_4Class_Image_Dataset", "walnut", "walnut4", "shell"))
    df = pd.DataFrame(rows)

    # проверки: все файлы существуют, нет дублей путей
    missing = [p for p in df["path"] if not (DATA / p).exists()]
    assert not missing, f"{len(missing)} files not found, e.g. {missing[:3]}"
    assert not df["path"].duplicated().any(), "duplicate paths"

    df.to_csv(OUT, index=False)
    summary = df.groupby(["class", "source", "form"]).agg(
        images=("path", "size"), groups=("group_id", "nunique"))
    print(summary.to_string())
    print("total:", len(df), "images,", df["group_id"].nunique(), "groups ->", OUT)


if __name__ == "__main__":
    main()
