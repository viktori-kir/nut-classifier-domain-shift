"""E2: линейная проба на источник (source shortcut).

Вопрос: можно ли по признакам модели (выход embed(), слой перед классификатором)
понять, из какого датасета картинка, если класс один и тот же?
Миндаль и кешью есть в двух источниках (AllerNuts и Dry Fruit), поэтому
проба делается внутри каждого из этих классов: 2 источника, случайный уровень 50%.

Протокол (зафиксирован до просмотра результатов):
  - признаки: best.pt каждого прогона, val-преобразование (Resize + CenterCrop),
    без замены фона - смотрим на исходные картинки с их родным фоном;
  - проба: StandardScaler + LogisticRegression(C=1, class_weight="balanced"),
    C не подбирается; обучение на train, оценка на val (группы не пересекаются);
  - метрика: balanced accuracy (среднее recall по двум источникам), 50% = угадывание;
  - главное число прогона: среднее по двум классам;
  - CI: кластерный bootstrap по group_merged внутри каждого (класс, источник).
    Групп в val мало (2-3 на источник), поэтому CI будут широкими.
  - E1 vs baseline: для пар <model>_sK и <model>_sK_bg разность с парным
    bootstrap (одни и те же группы для обеих моделей).

Запуск (Colab, GPU не нужен, CPU-сессии хватит):
    !python probe_source.py --runs /content/drive/MyDrive/DL_final/runs \
        --out /content/drive/MyDrive/DL_final/results
Результаты: e2_probe.csv (по прогонам и классам), e2_pairs.csv (baseline vs _bg).
Признаки кэшируются в <run>/probe_feats.npz: повторный запуск быстрый.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from models import build_model
from nutdata import NutDataset, build_transforms, CLASSES

PROBE_CLASSES = ["almond", "cashew"]
RUN_RE = re.compile(r"^(?P<model>[a-z0-9]+)_s(?P<seed>\d+)(?P<bg>_bg)?$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="/content/drive/MyDrive/DL_final/runs")
    p.add_argument("--data-root", default="/content/Datasets")
    p.add_argument("--splits", default="splits.csv")
    p.add_argument("--out", default="/content/drive/MyDrive/DL_final/results")
    p.add_argument("--B", type=int, default=2000, help="число bootstrap-повторов")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def probe_table(splits_csv):
    """Строки train и val только для миндаля и кешью."""
    df = pd.read_csv(splits_csv, keep_default_na=False)
    df = df[df["class"].isin(PROBE_CLASSES) & df["split"].isin(["train", "val"])]
    return df.reset_index(drop=True)


@torch.no_grad()
def extract(run_dir, df, data_root, device):
    """Признаки embed() для всех строк df; кэш в run_dir/probe_feats.npz."""
    cache = run_dir / "probe_feats.npz"
    # кэш годится, только если он новее best.pt (после дообучения best.pt меняется)
    if cache.exists() and cache.stat().st_mtime > (run_dir / "best.pt").stat().st_mtime:
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == list(df["path"]):       # кэш от той же таблицы
            return z["feats"]
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model = build_model(ckpt["model_name"], len(CLASSES), pretrained=False)  # веса всё равно из best.pt
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    ds = NutDataset(df, data_root, build_transforms(False))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    feats = [model.embed(x.to(device)).float().cpu().numpy() for x, _ in loader]
    feats = np.concatenate(feats)
    np.savez(cache, feats=feats, paths=np.array(df["path"]))
    return feats


def fit_predict(feats, df, cls):
    """Обучить пробу на train одного класса, вернуть предсказания источника на val."""
    tr = (df["class"] == cls) & (df["split"] == "train")
    va = (df["class"] == cls) & (df["split"] == "val")
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    clf.fit(feats[tr], df.loc[tr, "source"])
    return pd.Series(clf.predict(feats[va]), index=df.index[va])


def balanced_acc(correct, source):
    """Среднее recall по источникам. correct, source - массивы одной длины."""
    return np.mean([correct[source == s].mean() for s in np.unique(source)])


def bootstrap_index(val_df, rng):
    """Кластерный bootstrap: группы выбираются с возвращением внутри каждого источника,
    чтобы в выборке всегда были оба источника. Возвращает индексы строк."""
    idx = []
    for _, part in val_df.groupby("source"):
        groups = part.groupby("group_merged").groups          # группа -> индексы строк
        names = list(groups)
        for g in rng.choice(len(names), len(names), replace=True):
            idx.extend(groups[names[g]])
    return np.array(idx)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = probe_table(args.splits)
    val_df = {c: df[(df["class"] == c) & (df["split"] == "val")] for c in PROBE_CLASSES}

    # 1) признаки и предсказания пробы для каждого прогона
    correct = {}                                       # run -> {class: Series 0/1 на val}
    runs = sorted(d for d in Path(args.runs).iterdir() if (d / "best.pt").exists() and RUN_RE.match(d.name))
    for run_dir in runs:
        print(f"{run_dir.name}: features ...", flush=True)
        feats = extract(run_dir, df, args.data_root, device)
        correct[run_dir.name] = {
            c: (fit_predict(feats, df, c) == val_df[c]["source"]).astype(float) for c in PROBE_CLASSES}

    # 2) bootstrap: одни и те же выборки групп для всех прогонов -> можно считать парные разности
    rng = np.random.default_rng(args.seed)
    boot_idx = {c: [bootstrap_index(val_df[c], rng) for _ in range(args.B)] for c in PROBE_CLASSES}

    def scores(run):
        """Точечная оценка и B bootstrap-значений: по классам и среднее по классам."""
        res = {}
        for c in PROBE_CLASSES:
            corr, src = correct[run][c], val_df[c]["source"]
            point = balanced_acc(corr.values, src.values)
            boot = np.array([balanced_acc(corr.loc[i].values, src.loc[i].values) for i in boot_idx[c]])
            res[c] = (point, boot)
        res["mean"] = (np.mean([res[c][0] for c in PROBE_CLASSES]),
                       np.mean([res[c][1] for c in PROBE_CLASSES], axis=0))
        return res

    all_scores = {run: scores(run) for run in correct}
    rows = []
    for run, res in all_scores.items():
        m = RUN_RE.match(run)
        for c, (point, boot) in res.items():
            rows.append({"run": run, "model": m["model"], "seed": int(m["seed"]), "bg": bool(m["bg"]),
                         "class": c, "bal_acc": point,
                         "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                         "above_0.80": point > 0.80})
    probe = pd.DataFrame(rows)
    probe.to_csv(out / "e2_probe.csv", index=False)
    print(probe.round(3).to_string(index=False))

    # 3) E1 vs baseline: падение точности пробы (baseline - _bg), в процентных пунктах
    pairs = []
    for run in all_scores:
        if run + "_bg" in all_scores:
            base, bg = all_scores[run]["mean"], all_scores[run + "_bg"]["mean"]
            diff, boot = base[0] - bg[0], base[1] - bg[1]
            m = RUN_RE.match(run)
            pairs.append({"model": m["model"], "seed": int(m["seed"]),
                          "baseline": base[0], "bg": bg[0], "drop_pp": 100 * diff,
                          "ci_lo_pp": 100 * np.percentile(boot, 2.5), "ci_hi_pp": 100 * np.percentile(boot, 97.5),
                          "drop_ge_10pp": 100 * diff >= 10})
    if pairs:
        pairs = pd.DataFrame(pairs)
        pairs.to_csv(out / "e2_pairs.csv", index=False)
        print(pairs.round(3).to_string(index=False))
    else:
        print("no <run>/<run>_bg pairs yet: e2_pairs.csv not written")


if __name__ == "__main__":
    main()
