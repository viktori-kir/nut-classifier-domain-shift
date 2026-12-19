"""Галерея ошибок, сгруппированная по причинам (требование Option A, п. 5).

Шаг 1. Кандидаты: самые уверенные ошибки, по 3 на каждый истинный класс.
    python failure_gallery.py prepare --run resnet18_s0
    -> results/failure_causes_<run>.csv   (колонку cause заполняете вы)
    -> results/failure_candidates_<run>.jpg (пронумерованные фото, чтобы смотреть при разметке)

Шаг 2. Вы открываете csv и для каждой ошибки пишете причину в колонку cause.
Подсказки в csv: seeds_same_error (0-3) - та же ошибка у других seed этой модели;
e1_fixed (0-3) - сколько моделей с заменой фона (E1) отвечают правильно.
Причины:
    light       - свет: тёмное, пересвет, цветной оттенок, вспышка
    angle       - ракурс: сбоку, крупный план, объект обрезан
    background  - фон: пёстрая ткань, тарелка, пакет, ладонь, похожий на объект фон
    look_alike  - класс-двойник: объект правда похож на другой класс
    label_error - ошибка разметки (истинный класс указан неверно)
    scale       - много мелких объектов / объект слишком мелкий в кадре
    other       - другое (поясните в note)
Пустая cause -> строка не попадает в галерею. Нужно минимум 12.

Шаг 3. Рисунок:
    python failure_gallery.py draw --run resnet18_s0
    -> results/failure_gallery_<run>.png  (строка на каждую причину)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

CAUSES = ["light", "angle", "background", "look_alike", "label_error", "scale", "other"]


def test_files(test_root):
    return {p.name: p for p in Path(test_root).glob("*/*.jpg")}


def prepare(args):
    pred = pd.read_csv(Path(args.results) / f"test_predictions_{args.run}.csv", dtype={"conf": float})
    meta = pd.read_csv(args.metadata, dtype=str, keep_default_na=False)[["file", "angle", "notes"]]
    wrong = pred[pred["class"] != pred["pred"]].merge(meta, on="file", how="left")
    # самые уверенные ошибки, не больше per_class на истинный класс: галерея охватывает все классы
    cand = (wrong.sort_values("conf", ascending=False)
                 .groupby("class", group_keys=False).head(args.per_class)
                 .sort_values(["class", "conf"], ascending=[True, False]).reset_index(drop=True))
    cand.insert(0, "id", range(1, len(cand) + 1))
    # подсказки для разметки (не причина, а улики):
    # seeds_same_error - сколько из 3 seed этой модели дают ту же ошибку (систематическая или случайная);
    # e1_fixed - сколько из 3 моделей с заменой фона (E1) отвечают правильно (если много - вероятно, виноват фон)
    base = args.run.rsplit("_s", 1)[0]
    def preds(run):
        f = Path(args.results) / f"test_predictions_{run}.csv"
        return pd.read_csv(f).set_index("file")["pred"] if f.exists() else None
    same = [p for p in (preds(f"{base}_s{s}") for s in range(3)) if p is not None]
    e1 = [p for p in (preds(f"resnet18_s{s}_bg") for s in range(3)) if p is not None]
    cand["seeds_same_error"] = [sum(p[f] == w for p in same) for f, w in zip(cand["file"], cand["pred"])]
    cand["e1_fixed"] = [sum(p[f] == t for p in e1) for f, t in zip(cand["file"], cand["class"])]
    cand["cause"], cand["note"] = "", ""
    cols = ["id", "file", "class", "pred", "conf", "form", "count", "light", "background", "angle",
            "session", "notes", "seeds_same_error", "e1_fixed", "cause", "note"]
    out = Path(args.results) / f"failure_causes_{args.run}.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists (your labels!). Use --force to overwrite.")
    cand[cols].to_csv(out, index=False)
    print(f"{len(wrong)} errors in total, {len(cand)} candidates -> {out}")
    contact_sheet(cand, test_files(args.test_root), Path(args.results) / f"failure_candidates_{args.run}.jpg")


def contact_sheet(df, files, path, cell=300, cols=6):
    """Пронумерованные фото кандидатов: номер = id в csv."""
    rows = (len(df) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 30)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(df.itertuples()):
        x, y = (i % cols) * cell, (i // cols) * (cell + 30)
        if r.file in files:
            with Image.open(files[r.file]) as im:
                im = im.convert("RGB")
                im.thumbnail((cell - 8, cell - 8))
                sheet.paste(im, (x + 4, y + 4))
        draw.text((x + 6, y + cell), f"#{r.id} {r._3} -> {r.pred} ({r.conf:.2f})", fill="black")
    sheet.save(path, quality=88)
    print(f"contact sheet -> {path}")


def draw(args):
    path = Path(args.results) / f"failure_causes_{args.run}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[df["cause"].str.strip() != ""].copy()
    df["cause"] = df["cause"].str.strip()
    bad = sorted(set(df["cause"]) - set(CAUSES))
    assert not bad, f"unknown causes {bad}; allowed: {CAUSES}"
    assert len(df) >= 12, f"only {len(df)} labelled errors, the assignment needs at least 12"
    counts = df["cause"].value_counts()
    print("errors per cause:\n" + counts.to_string())

    files = test_files(args.test_root)
    groups = [(c, df[df["cause"] == c]) for c in CAUSES if c in counts]
    ncols = min(max(len(g) for _, g in groups), args.max_per_row)
    fig, axes = plt.subplots(len(groups), ncols, figsize=(2.6 * ncols, 3.0 * len(groups)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for row, (cause, g) in enumerate(groups):
        for col, r in enumerate(g.head(ncols).itertuples()):
            ax = axes[row, col]
            with Image.open(files[r.file]) as im:
                im = im.convert("RGB")
                im.thumbnail((400, 400))
                ax.imshow(im)
            ax.set_title(f"{r._3} -> {r.pred} ({float(r.conf):.2f})\n{r.light}, {r.background}, {r.count}",
                         fontsize=7)
        axes[row, 0].text(-0.08, 0.5, f"{cause}\n(n={len(g)})", transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=10, fontweight="bold")
    fig.suptitle(f"Failure gallery by cause: {args.run}, phone test set (true -> predicted, confidence)")
    fig.tight_layout(rect=(0.06, 0, 1, 0.97))
    out = Path(args.results) / f"failure_gallery_{args.run}.png"
    fig.savefig(out, dpi=110)
    print(f"gallery -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "draw"])
    ap.add_argument("--run", default="resnet18_s0", help="какой прогон разбирать")
    ap.add_argument("--results", default="results")
    ap.add_argument("--metadata", default="metadata.csv")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--per-class", type=int, default=3, help="кандидатов на истинный класс")
    ap.add_argument("--max-per-row", type=int, default=6, help="фото в строке галереи")
    ap.add_argument("--force", action="store_true", help="перезаписать csv с разметкой")
    a = ap.parse_args()
    prepare(a) if a.step == "prepare" else draw(a)
