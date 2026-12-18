"""Ищет почти одинаковые картинки по перцептивному хэшу и объединяет их группы.

Два шага: быстрый поиск кандидатов по 64-битному pHash, затем проверка
кандидатов по 256-битному pHash (он видит детали объекта, а не только фон).

Запуск из корня репозитория (после build_manifest.py):  python find_duplicates.py
Читает manifest.csv, добавляет в него колонку group_merged и сохраняет обратно.
Пишет duplicates.csv со всеми найденными парами.
"""
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

DATA = Path("../Datasets")
MANIFEST = Path("manifest.csv")
HASHES = Path("hashes.csv")        # кэш: второй запуск не пересчитывает хэши
DUPLICATES = Path("duplicates.csv")
CANDIDATE_THRESHOLD = 6            # шаг 1: кандидаты, pHash 8x8 (64 бита) отличается не больше чем в 6 битах
THRESHOLD = 20                     # шаг 2: дубль, если pHash 16x16 (256 бит) отличается не больше чем в 20 битах


def compute_hashes(paths):
    """Два pHash каждой картинки: 8x8 (16 hex-символов) и 16x16 (64 hex-символа).
    Берёт из кэша, если там уже есть оба хэша для всех путей."""
    if HASHES.exists():
        cached = pd.read_csv(HASHES, dtype=str).set_index("path")
        if {"phash8", "phash16"} <= set(cached.columns) and set(paths) <= set(cached.index):
            return cached.loc[paths, "phash8"].tolist(), cached.loc[paths, "phash16"].tolist()
    h8, h16 = [], []
    for i, p in enumerate(paths):
        with Image.open(DATA / p) as im:
            gray = im.convert("L")
            h8.append(str(imagehash.phash(gray)))
            h16.append(str(imagehash.phash(gray, hash_size=16)))
        if i % 2000 == 0:
            print(f"hashing {i}/{len(paths)}")
    pd.DataFrame({"path": paths, "phash8": h8, "phash16": h16}).to_csv(HASHES, index=False)
    return h8, h16


# POPCOUNT[b] = число единичных битов в байте b (0..255)
POPCOUNT = np.array([bin(b).count("1") for b in range(256)], dtype=np.uint8)


def close_pairs(h, threshold, chunk=500):
    """Все пары (i, j, dist) с i < j и расстоянием Хэмминга <= threshold.
    Сравниваем кусок из chunk хэшей со всеми сразу, чтобы не делать цикл на 29 000^2 пар."""
    pairs = []
    for start in range(0, len(h), chunk):
        x = h[start:start + chunk, None] ^ h[None, :]                 # XOR: единицы там, где биты различаются
        dist = POPCOUNT[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)   # считаем единицы по 8 байтам
        i, j = np.nonzero(dist <= threshold)
        keep = (i + start) < j                                       # каждая пара один раз, без (i, i)
        for a, b in zip(i[keep], j[keep]):
            pairs.append((a + start, b, int(dist[a, b])))
    return pairs


def merge_groups(groups, pairs):
    """Union-find: если две картинки - дубли, их группы становятся одной группой."""
    parent = {g: g for g in set(groups)}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]   # сокращаем путь, чтобы следующие поиски были быстрее
            g = parent[g]
        return g

    for i, j, _ in pairs:
        a, b = find(groups[i]), find(groups[j])
        if a != b:
            parent[b] = a
    return [find(g) for g in groups]


def main():
    df = pd.read_csv(MANIFEST, keep_default_na=False)
    h8, h16 = compute_hashes(df["path"].tolist())
    h = np.array([int(x, 16) for x in h8], dtype=np.uint64)

    # шаг 1: кандидаты по 64-битному хэшу (быстро, но много ложных пар на однотонном фоне)
    candidates = close_pairs(h, CANDIDATE_THRESHOLD)
    # шаг 2: оставляем только пары, близкие и по 256-битному хэшу
    big = [int(x, 16) for x in h16]
    pairs = []
    for i, j, _ in candidates:
        d16 = bin(big[i] ^ big[j]).count("1")      # расстояние Хэмминга между 256-битными хэшами
        if d16 <= THRESHOLD:
            pairs.append((i, j, d16))
    print(f"candidates (64-bit <= {CANDIDATE_THRESHOLD}): {len(candidates)}")
    dup = pd.DataFrame(pairs, columns=["i", "j", "dist"])
    for side in ("i", "j"):
        dup[f"path_{side}"] = df["path"].values[dup[side]]
        for col in ("class", "source", "group_id"):
            dup[f"{col}_{side}"] = df[col].values[dup[side]]
    dup.drop(columns=["i", "j"]).to_csv(DUPLICATES, index=False)

    print(f"duplicates (256-bit <= {THRESHOLD}): {len(dup)}")
    print("by distance:", dup["dist"].value_counts().sort_index().to_dict())
    print("same group (ничего не меняют):", (dup["group_id_i"] == dup["group_id_j"]).sum())
    print("different groups, same source:", ((dup["group_id_i"] != dup["group_id_j"])
                                             & (dup["source_i"] == dup["source_j"])).sum())
    cross_src = dup[dup["source_i"] != dup["source_j"]]
    print("different sources:", len(cross_src))
    cross_cls = dup[dup["class_i"] != dup["class_j"]]
    if len(cross_cls):
        print(f"different classes: {len(cross_cls)} (НЕ объединяем, проверьте глазами):")
        print(cross_cls[["path_i", "path_j", "dist"]].head(20).to_string())

    # объединяем группы только для пар одного класса: пара из разных классов -
    # это либо ложное срабатывание (маленький орех на одинаковом фоне), либо ошибка разметки,
    # и в обоих случаях склеивать через неё группы двух классов нельзя
    cls = df["class"].values
    same_class_pairs = [(i, j, d) for i, j, d in pairs if cls[i] == cls[j]]
    df["group_merged"] = merge_groups(df["group_id"].tolist(), same_class_pairs)
    sizes = df.groupby("group_merged").size().sort_values(ascending=False)
    print(f"groups: {df['group_id'].nunique()} -> {df['group_merged'].nunique()} after merging")
    print("largest merged groups:\n", sizes.head(10).to_string())
    df.to_csv(MANIFEST, index=False)


if __name__ == "__main__":
    main()
