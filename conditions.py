"""Где ломается: baseline против E1 по условиям съёмки (exploratory, post-hoc).

Только сохранённые предсказания (results/test_predictions_*.csv), тест заново не прогоняется.
    python conditions.py
    -> results/conditions_e1.csv   (по каждому значению фактора: n, macro-F1 baseline и E1, разность, 95% CI)
    -> results/conditions_e1.png   (по панели на фактор)

Для каждого значения фактора (например background = cloth):
  macro-F1 по классам, которые есть в этой подгруппе (как в E3 в analyze.py),
  для 3 seed baseline (resnet18_s*) и 3 seed E1 (resnet18_s*_bg); берём среднее по seed.
CI разности (E1 - baseline): кластерный bootstrap по сессиям внутри подгруппы; одни и те же
выборки сессий для всех 6 моделей, поэтому разность парная и усреднённая по seed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nutdata import CLASSES

FACTORS = {"background": None, "light": None,
           "count": ["1", "2-5", "6-10", "11-15"], "angle": ["top", "side", "close"]}
SEEDS = (0, 1, 2)
B = 2000
K = len(CLASSES)


def macro_f1(y, p, labels):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)[labels]
    fp, fn = cm.sum(0)[labels] - tp, cm.sum(1)[labels] - tp
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean()


def main(results="results", metadata="metadata.csv"):
    meta = pd.read_csv(metadata, dtype=str, keep_default_na=False)
    y = meta["class"].map(CLASSES.index).to_numpy()
    preds = {}
    for kind, suffix in (("base", ""), ("bg", "_bg")):
        for s in SEEDS:
            p = pd.read_csv(Path(results) / f"test_predictions_resnet18_s{s}{suffix}.csv").set_index("file")
            preds[(kind, s)] = p.loc[meta["file"], "pred"].map(CLASSES.index).to_numpy()   # порядок как в metadata

    rng = np.random.default_rng(0)
    rows = []
    for factor, order in FACTORS.items():
        values = order or sorted(meta[factor].unique())
        for v in values:
            idx = np.where(meta[factor].to_numpy() == v)[0]
            if len(idx) == 0:
                continue
            labels = np.unique(y[idx])
            score = lambda kind, ii: np.mean([macro_f1(y[ii], preds[(kind, s)][ii], labels) for s in SEEDS])
            base, bg = score("base", idx), score("bg", idx)
            sess = meta["session"].to_numpy()[idx]
            uniq = np.unique(sess)
            members = {u: idx[sess == u] for u in uniq}
            diffs = []
            for _ in range(B):
                ii = np.concatenate([members[u] for u in rng.choice(uniq, len(uniq))])
                diffs.append(score("bg", ii) - score("base", ii))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({"factor": factor, "value": v, "n": len(idx), "sessions": len(uniq),
                         "macro_f1_base": base, "macro_f1_bg": bg, "diff": bg - base,
                         "ci_lo": lo, "ci_hi": hi, "above_0": lo > 0})
    df = pd.DataFrame(rows)
    out = Path(results) / "conditions_e1.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
    print(f"-> {out}")
    plot(df, Path(results) / "conditions_e1.png")


def plot(df, path):
    factors = list(FACTORS)
    fig, axes = plt.subplots(1, len(factors), figsize=(4.2 * len(factors), 3.8), sharey=True)
    for ax, f in zip(axes, factors):
        d = df[df["factor"] == f].reset_index(drop=True)
        x = np.arange(len(d))
        ax.plot(x, d["macro_f1_base"], "o", color="tab:gray", label="baseline (3 seeds)")
        ax.plot(x, d["macro_f1_bg"], "o", color="tab:blue", label="E1 background rand. (3 seeds)")
        for i, r in d.iterrows():
            ax.annotate("", xy=(i, r["macro_f1_bg"]), xytext=(i, r["macro_f1_base"]),
                        arrowprops=dict(arrowstyle="->", color="tab:green" if r["above_0"] else "tab:red", lw=1.2))
        ax.set_xticks(x, [f"{v}\nn={n}" for v, n in zip(d["value"], d["n"])], fontsize=8)
        ax.set_title(f)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("phone macro-F1 (mean over seeds)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Phone macro-F1 by condition: baseline vs E1 (green arrow: 95% CI of the difference above 0)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
