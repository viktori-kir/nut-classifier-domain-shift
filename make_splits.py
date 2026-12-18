"""Делит обучающие картинки на train / val (80/20) по группам.

Запуск из корня репозитория (после find_duplicates.py):  python make_splits.py
Читает manifest.csv, пишет splits.csv. Тестовый набор сюда не входит.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

MANIFEST = "manifest.csv"
OUT = "splits.csv"
SEED = 42
PURGE = 8      # в потоковых источниках выбрасываем из train до 8 кадров рядом с каждым кадром val


def purge_neighbours(df, purge):
    """Для последовательностей (seq != ""): train-кадры, которые стоят не дальше purge позиций
    от какого-нибудь val-кадра той же последовательности, помечаем как 'purged'.
    Так один и тот же объект на границе двух кусков не окажется и в train, и в val."""
    for seq, part in df[df["seq"] != ""].groupby("seq"):
        val_pos = np.sort(part.loc[part["split"] == "val", "seq_pos"].to_numpy())
        if len(val_pos) == 0:
            continue
        train = part[part["split"] == "train"]
        pos = train["seq_pos"].to_numpy()
        k = np.searchsorted(val_pos, pos)                       # ближайшие val-позиции слева и справа
        left = np.abs(pos - val_pos[np.clip(k - 1, 0, len(val_pos) - 1)])
        right = np.abs(val_pos[np.clip(k, 0, len(val_pos) - 1)] - pos)
        near = np.minimum(left, right) <= purge
        df.loc[train.index[near], "split"] = "purged"
    return df


def main():
    df = pd.read_csv(MANIFEST, keep_default_na=False)

    # стратифицируем по сочетанию класс + источник + вид, чтобы в val были все такие сочетания
    strata = df["class"] + "|" + df["source"] + "|" + df["form"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(df, strata, groups=df["group_merged"]))   # 1 фолд из 5 = 20%

    df["split"] = "train"
    df.loc[df.index[val_idx], "split"] = "val"
    df = purge_neighbours(df, PURGE)

    # проверка 1: ни одна группа не попала одновременно в train и val
    train_groups = set(df.loc[df["split"] == "train", "group_merged"])
    val_groups = set(df.loc[df["split"] == "val", "group_merged"])
    assert not train_groups & val_groups, "group leakage between train and val"

    df[["path", "class", "source", "form", "group_merged", "split"]].to_csv(OUT, index=False)

    table = pd.crosstab([df["class"], df["source"], df["form"]], df["split"], margins=True)
    table["val_share"] = (table["val"] / (table["train"] + table["val"])).round(3)
    print(table.to_string())


if __name__ == "__main__":
    main()
