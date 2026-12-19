"""Анализ результатов: гипотезы H1-H4, E1 и E3. Только читает сохранённые логиты.
Запуск (после predict.py), из корня репозитория:
    python analyze.py --runs /content/drive/MyDrive/DL_final/runs --out results

Bootstrap кластерный: на тесте пересэмплируются сессии съёмки (session),
на val - группы (group_merged), потому что кадры одной сессии/группы не независимы.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar

from nutdata import CLASSES

K = len(CLASSES)
B = 2000                 # число bootstrap-повторов
ECE_BINS = 15
TARGET_ACC = 0.95        # H4: точность на отвеченных картинках на val
TARGET_COVERAGE = 0.95   # H4, запасной вариант: доля отвеченных на val


# ---------------- метрики ----------------
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1(y, p, labels=None):
    """Macro-F1 через матрицу ошибок (быстрее sklearn в bootstrap-цикле).
    labels: по каким классам усреднять (по умолчанию все 8)."""
    labels = np.arange(K) if labels is None else np.asarray(labels)
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)   # строки - правда, столбцы - прогноз
    tp = np.diag(cm)[labels]
    fp = cm.sum(0)[labels] - tp
    fn = cm.sum(1)[labels] - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f1.mean()


def per_class_f1(y, p):
    return np.array([macro_f1(y, p, [c]) for c in range(K)])


def ece(probs, y, bins=ECE_BINS):
    """Expected Calibration Error: средняя |точность - уверенность| по корзинам уверенности."""
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def fit_temperature(logits, y):
    """Temperature scaling: одно число T, минимизирующее NLL на val. probs = softmax(logits / T)."""
    def nll(t):
        p = softmax(logits / t)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def threshold_for_accuracy(conf, correct, target):
    """Самый низкий порог уверенности, при котором точность на отвеченных >= target (макс. покрытие)."""
    order = np.argsort(-conf)
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    ok = np.where(cum_acc >= target)[0]
    return np.inf if len(ok) == 0 else conf[order][ok.max()]


def selective(conf, correct, thr):
    answered = conf >= thr
    cov = answered.mean()
    acc = correct[answered].mean() if answered.any() else np.nan
    return cov, acc


# ---------------- bootstrap ----------------
def cluster_bootstrap(clusters, n_boot, rng):
    """Список массивов индексов: каждый - пересэмплированные с возвращением кластеры."""
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    members = {c: np.where(clusters == c)[0] for c in uniq}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        out.append(np.concatenate([members[c] for c in pick]))
    return out


def ci(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return lo, hi


# ---------------- загрузка ----------------
def load_runs(runs_dir, suffix=""):
    """suffix="" - обычные прогоны <model>_s<seed>; suffix="_bg" - прогоны E1."""
    runs = {}
    for d in sorted(Path(runs_dir).iterdir()):
        m = re.fullmatch(r"(cnn|resnet18)_s(\d+)" + re.escape(suffix), d.name)
        if m and (d / "test_logits.npy").exists():
            runs[(m.group(1), int(m.group(2)))] = {
                s: (np.load(d / f"{s}_logits.npy"), np.load(d / f"{s}_labels.npy")) for s in ("val", "test")}
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--metadata", default="metadata.csv")
    ap.add_argument("--test-root", default="test_set")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    runs = load_runs(args.runs)
    assert runs, "no runs with test_logits.npy - run predict.py first"
    bg_runs = load_runs(args.runs, "_bg")                 # E1; H1-H4 и E3 считаются только по обычным прогонам
    print("runs:", sorted(runs), "| E1 runs:", sorted(bg_runs))

    splits = pd.read_csv(args.splits, keep_default_na=False)
    val_tab = splits[splits["split"] == "val"].reset_index(drop=True)      # тот же порядок, что в загрузчике
    test_tab = pd.read_csv(args.metadata, dtype=str, keep_default_na=False)
    yv = np.array([CLASSES.index(c) for c in val_tab["class"]])
    yt = np.array([CLASSES.index(c) for c in test_tab["class"]])
    for key, r in {**runs, **{k + ("bg",): v for k, v in bg_runs.items()}}.items():   # порядок строк совпадает с логитами
        assert (r["val"][1] == yv).all() and (r["test"][1] == yt).all(), f"label order mismatch in {key}"

    # одни и те же bootstrap-выборки для всех моделей -> сравнения парные
    bv = cluster_bootstrap(val_tab["group_merged"], B, rng)
    bt = cluster_bootstrap(test_tab["session"], B, rng)

    # ---- предсказания и общие метрики ----
    pred = {}
    rows = []
    for (model, seed), r in sorted(runs.items()):
        pv, pt = softmax(r["val"][0]), softmax(r["test"][0])
        pred[(model, seed)] = {"pv": pv, "pt": pt, "yhat_v": pv.argmax(1), "yhat_t": pt.argmax(1)}
        rows.append({"model": model, "seed": seed,
                     "val_acc": (pv.argmax(1) == yv).mean(), "val_macro_f1": macro_f1(yv, pv.argmax(1)),
                     "test_acc": (pt.argmax(1) == yt).mean(), "test_macro_f1": macro_f1(yt, pt.argmax(1))})
        tp = test_tab[["file", "class", "form", "light", "background", "count", "session"]].copy()
        tp["pred"] = [CLASSES[i] for i in pt.argmax(1)]
        tp["conf"] = pt.max(1)
        tp.to_csv(out / f"test_predictions_{model}_s{seed}.csv", index=False)
    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(out / "runs.csv", index=False)
    print("\n== per run ==\n", runs_df.round(4).to_string(index=False))
    seeds = sorted({s for _, s in runs})

    # ---- H1: ResNet vs CNN на тесте, парный bootstrap по каждому seed ----
    h1 = []
    for s in seeds:
        if ("cnn", s) not in pred or ("resnet18", s) not in pred:
            continue
        a, b = pred[("resnet18", s)]["yhat_t"], pred[("cnn", s)]["yhat_t"]
        diffs = [macro_f1(yt[i], a[i]) - macro_f1(yt[i], b[i]) for i in bt]
        lo, hi = ci(diffs)
        h1.append({"seed": s, "diff_resnet_minus_cnn": macro_f1(yt, a) - macro_f1(yt, b),
                   "ci_lo": lo, "ci_hi": hi, "above_0": lo > 0})
    h1 = pd.DataFrame(h1)
    h1.to_csv(out / "h1.csv", index=False)
    print("\n== H1: test macro-F1 (ResNet - CNN) ==\n", h1.round(4).to_string(index=False))


    # ---- E1: замена фона vs обычная аугментация, та же модель и seed, парный bootstrap ----
    e1, e1_cls = [], []
    for (model, s), r in sorted(bg_runs.items()):
        if (model, s) not in pred:
            continue
        a = softmax(r["test"][0]).argmax(1)                # с заменой фона
        b = pred[(model, s)]["yhat_t"]                     # baseline
        diffs = [macro_f1(yt[i], a[i]) - macro_f1(yt[i], b[i]) for i in bt]
        lo, hi = ci(diffs)
        e1.append({"model": model, "seed": s,
                   "val_macro_f1_base": macro_f1(yv, pred[(model, s)]["yhat_v"]),
                   "val_macro_f1_bg": macro_f1(yv, softmax(r["val"][0]).argmax(1)),
                   "test_macro_f1_base": macro_f1(yt, b), "test_macro_f1_bg": macro_f1(yt, a),
                   "diff_bg_minus_base": macro_f1(yt, a) - macro_f1(yt, b),
                   "ci_lo": lo, "ci_hi": hi, "above_0": lo > 0})
        fa, fb = per_class_f1(yt, a), per_class_f1(yt, b)  # по классам - exploratory
        for c in range(K):
            e1_cls.append({"model": model, "seed": s, "class": CLASSES[c],
                           "test_f1_base": fb[c], "test_f1_bg": fa[c], "diff": fa[c] - fb[c]})
        tp = test_tab[["file", "class", "form", "light", "background", "count", "session"]].copy()
        tp["pred"] = [CLASSES[i] for i in a]
        tp["conf"] = softmax(r["test"][0]).max(1)
        tp.to_csv(out / f"test_predictions_{model}_s{s}_bg.csv", index=False)
    if e1:
        e1 = pd.DataFrame(e1)
        e1.to_csv(out / "e1.csv", index=False)
        pd.DataFrame(e1_cls).to_csv(out / "e1_per_class.csv", index=False)
        print("\n== E1: test macro-F1 (bg - baseline) ==\n", e1.round(4).to_string(index=False))
        for model, g in e1.groupby("model"):
            print(f"  {model}: CI above 0 for {g['above_0'].sum()}/{len(g)} seeds "
                  f"(E1 confirmed only if all of the registered 3 seeds)")


    # ---- H2: падение val -> test; val и test пересэмплируются независимо ----
    h2 = []
    drops = {}
    for (model, s), p in sorted(pred.items()):
        d = np.array([macro_f1(yv[iv], p["yhat_v"][iv]) - macro_f1(yt[it], p["yhat_t"][it])
                      for iv, it in zip(bv, bt)])
        drops[(model, s)] = d
        lo, hi = ci(d)
        h2.append({"model": model, "seed": s, "what": "drop val->test",
                   "value": macro_f1(yv, p["yhat_v"]) - macro_f1(yt, p["yhat_t"]), "ci_lo": lo, "ci_hi": hi})
    for s in seeds:
        if ("cnn", s) in drops and ("resnet18", s) in drops:
            d = drops[("cnn", s)] - drops[("resnet18", s)]
            point = [r["value"] for r in h2 if r["seed"] == s]
            lo, hi = ci(d)
            h2.append({"model": "cnn-resnet18", "seed": s, "what": "drop_cnn - drop_resnet",
                       "value": point[0] - point[1], "ci_lo": lo, "ci_hi": hi})
    h2 = pd.DataFrame(h2)
    h2["above_0"] = h2["ci_lo"] > 0
    h2.to_csv(out / "h2.csv", index=False)
    print("\n== H2: domain drop ==\n", h2.round(4).to_string(index=False))

    # ---- H3: калибровка ----
    h3 = []
    for (model, s), p in sorted(pred.items()):
        lv, lt = runs[(model, s)]["val"][0], runs[(model, s)]["test"][0]
        T = fit_temperature(lv, yv)
        conf_t, corr_t = p["pt"].max(1), p["yhat_t"] == yt
        gaps = [conf_t[i].mean() - corr_t[i].mean() for i in bt]
        lo, hi = ci(gaps)
        e = {f"ece_{sp}_{when}": ece(softmax(l / t), y)
             for sp, l, y in (("val", lv, yv), ("test", lt, yt)) for when, t in (("before", 1.0), ("after", T))}
        rel_val = (e["ece_val_before"] - e["ece_val_after"]) / e["ece_val_before"]
        rel_test = (e["ece_test_before"] - e["ece_test_after"]) / e["ece_test_before"]
        h3.append({"model": model, "seed": s, "T": T,
                   "test_conf_minus_acc": conf_t.mean() - corr_t.mean(), "gap_ci_lo": lo, "gap_ci_hi": hi,
                   **e, "rel_ece_reduction_val": rel_val, "rel_ece_reduction_test": rel_test,
                   "a_overconfident": lo > 0, "b_helps_less_on_test": rel_test < rel_val})
        if s == seeds[0]:
            reliability_plot(lv, lt, yv, yt, T, out / f"reliability_{model}_s{s}.png", f"{model} seed {s}")
    h3 = pd.DataFrame(h3)
    h3.to_csv(out / "h3.csv", index=False)
    print("\n== H3: calibration ==\n", h3.round(4).to_string(index=False))

    # ---- H4: selective prediction ----
    h4 = []
    for (model, s), p in sorted(pred.items()):
        cv, okv = p["pv"].max(1), p["yhat_v"] == yv
        ct, okt = p["pt"].max(1), p["yhat_t"] == yt
        for mode, thr in (("target_acc_%.2f" % TARGET_ACC, threshold_for_accuracy(cv, okv, TARGET_ACC)),
                          ("target_cov_%.2f" % TARGET_COVERAGE, np.quantile(cv, 1 - TARGET_COVERAGE))):
            cov_v, acc_v = selective(cv, okv, thr)
            cov_t, acc_t = selective(ct, okt, thr)
            acc_b = [selective(ct[i], okt[i], thr)[1] for i in bt]
            dcov_b = [selective(cv[iv], okv[iv], thr)[0] - selective(ct[it], okt[it], thr)[0]
                      for iv, it in zip(bv, bt)]
            a_lo, a_hi = ci(acc_b)
            c_lo, c_hi = ci(dcov_b)
            h4.append({"model": model, "seed": s, "mode": mode, "threshold": thr,
                       "everything_answered_on_val": cov_v == 1.0,
                       "val_coverage": cov_v, "val_acc": acc_v, "test_coverage": cov_t, "test_acc": acc_t,
                       "test_acc_ci_lo": a_lo, "test_acc_ci_hi": a_hi,
                       "cov_val_minus_test_ci_lo": c_lo, "cov_val_minus_test_ci_hi": c_hi,
                       "a_confirmed": a_hi < TARGET_ACC, "b_confirmed": c_lo > 0})
        if s == seeds[0]:
            coverage_plot(cv, okv, ct, okt, out / f"coverage_{model}_s{s}.png", f"{model} seed {s}")
    h4 = pd.DataFrame(h4)
    h4.to_csv(out / "h4.csv", index=False)
    print("\n== H4: selective prediction ==\n", h4.round(4).to_string(index=False))

    # ---- E3: по классам, по условиям, по форме ----
    e3_cls = []
    for (model, s), p in sorted(pred.items()):
        fv, ft = per_class_f1(yv, p["yhat_v"]), per_class_f1(yt, p["yhat_t"])
        for c in range(K):
            e3_cls.append({"model": model, "seed": s, "class": CLASSES[c],
                           "val_f1": fv[c], "test_f1": ft[c], "drop": fv[c] - ft[c]})
    e3_cls = pd.DataFrame(e3_cls)
    e3_cls.to_csv(out / "e3_per_class.csv", index=False)
    summary = e3_cls.groupby(["model", "class"])["drop"].mean().unstack(0).round(3)
    print("\n== E3: per-class F1 drop (mean over seeds) ==\n", summary.to_string())
    for model in summary.columns:
        print(f"  largest drop for {model}: {summary[model].idxmax()}")

    e3_cond = []
    for (model, s), p in sorted(pred.items()):
        for col in ("light", "background", "form", "count"):
            for val, sub in test_tab.groupby(col):
                idx = sub.index.to_numpy()
                present = np.unique(yt[idx])
                sub_boot = cluster_bootstrap(sub["session"], 500, rng)
                vals = [macro_f1(yt[idx][i], p["yhat_t"][idx][i], present) for i in sub_boot]
                lo, hi = ci(vals)
                e3_cond.append({"model": model, "seed": s, "factor": col, "value": val, "n": len(idx),
                                "macro_f1": macro_f1(yt[idx], p["yhat_t"][idx], present), "ci_lo": lo, "ci_hi": hi})
    e3_cond = pd.DataFrame(e3_cond)
    e3_cond.to_csv(out / "e3_conditions.csv", index=False)

    e3_form = []
    for (model, s), p in sorted(pred.items()):
        for cls in ("peanut", "pistachio", "hazelnut"):
            for form in ("shell", "kernel"):
                sub = test_tab[(test_tab["class"] == cls) & (test_tab["form"] == form)]
                idx = sub.index.to_numpy()
                hit = p["yhat_t"][idx] == yt[idx]
                vals = [hit[i].mean() for i in cluster_bootstrap(sub["session"], 500, rng)]
                lo, hi = ci(vals)
                e3_form.append({"model": model, "seed": s, "class": cls, "form": form, "n": len(idx),
                                "recall": hit.mean(), "ci_lo": lo, "ci_hi": hi})
    e3_form = pd.DataFrame(e3_form)
    e3_form.to_csv(out / "e3_forms.csv", index=False)
    print("\n== E3: recall by form (mean over seeds) ==\n",
          e3_form.groupby(["model", "class", "form"])["recall"].mean().unstack().round(3).to_string())

    # ---- матрица ошибок и галерея ошибок (seed с наименьшим номером) ----
    for model in sorted({m for m, _ in pred}):
        p = pred[(model, seeds[0])]
        confusion_plot(yt, p["yhat_t"], out / f"confusion_test_{model}_s{seeds[0]}.png", f"{model} seed {seeds[0]}, test")
        failure_gallery(test_tab, args.test_root, yt, p, out / f"failures_{model}_s{seeds[0]}.png", n=16)
    print(f"\nall tables and figures -> {out}/")


# ---------------- графики ----------------
def reliability_plot(lv, lt, yv, yt, T, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    edges = np.linspace(0, 1, ECE_BINS + 1)
    for ax, (name, l, y) in zip(axes, (("val", lv, yv), ("test (phone)", lt, yt))):
        for t, style in ((1.0, "o-"), (T, "s--")):
            pr = softmax(l / t)
            conf, corr = pr.max(1), pr.argmax(1) == y
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.sum() >= 5:
                    xs.append(conf[m].mean())
                    ys.append(corr[m].mean())
            ax.plot(xs, ys, style, label=f"T={t:.2f}, ECE={ece(pr, y):.3f}")
        ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
        ax.set(title=name, xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.suptitle(f"Reliability diagram: {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def coverage_plot(cv, okv, ct, okt, path, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, c, ok in (("val", cv, okv), ("test (phone)", ct, okt)):
        order = np.argsort(-c)
        n = np.arange(1, len(c) + 1)
        ax.plot(n / len(c), np.cumsum(ok[order]) / n, label=name)
    ax.axhline(TARGET_ACC, color="gray", ls=":", lw=1)
    ax.set(xlabel="coverage (share answered)", ylabel="accuracy on answered", title=title, ylim=(0, 1.01))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def confusion_plot(y, p, path, title):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(K):
        for j in range(K):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(K), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(K), CLASSES)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def failure_gallery(test_tab, test_root, y, p, path, n=16):
    """Самые уверенные ошибки на тесте: истинный класс, прогноз, уверенность, условия съёмки."""
    wrong = np.where(p["yhat_t"] != y)[0]
    wrong = wrong[np.argsort(-p["pt"].max(1)[wrong])][:n]
    if len(wrong) == 0:
        return
    files = {q.name: q for q in Path(test_root).glob("*/*.jpg")}
    cols = 4
    rows = (len(wrong) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.6 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, wrong):
        r = test_tab.iloc[i]
        with Image.open(files[r["file"]]) as im:
            im.thumbnail((400, 400))
            ax.imshow(im)
        ax.set_title(f"true {CLASSES[y[i]]} -> {CLASSES[p['yhat_t'][i]]} ({p['pt'][i].max():.2f})\n"
                     f"{r['light']}, {r['background']}, {r['count']}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
