"""Демо на случайных фото: N случайных картинок за раз, предсказание для каждой.

    python demo2.py --weights weights/resnet18_s0_bg/best.pt
    python demo2.py --weights weights/resnet18_s0_bg/best.pt --n 10 --seed 7 --threshold 0.9 --grid demo_grid.jpg
    python demo2.py --weights weights/resnet18_s0_bg/best.pt --folder my_new_photos

По умолчанию фото берутся из test_set/, истинный класс - из metadata.csv.
Для своей папки истинный класс неизвестен (печатается "-").
Порог: как в demo.py (95% покрытия на val), или свой через --threshold.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps

from demo import coverage_threshold, find_val_logits
from models import build_model
from nutdata import CLASSES, build_transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="best.pt одного прогона")
    ap.add_argument("--folder", default="test_set", help="откуда брать фото (ищутся все *.jpg внутри)")
    ap.add_argument("--metadata", default="metadata.csv", help="истинные классы для test_set")
    ap.add_argument("--n", type=int, default=10, help="сколько случайных фото")
    ap.add_argument("--seed", type=int, default=None, help="seed выбора фото (без него - каждый раз новые)")
    ap.add_argument("--threshold", type=float, default=None, help="порог уверенности; по умолчанию 95%% покрытия на val")
    ap.add_argument("--grid", default=None, help="сохранить картинку-сетку с подписями, например demo_grid.jpg")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Path(args.weights)
    ckpt = torch.load(weights, map_location=device)
    model = build_model(ckpt["model_name"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    thr = args.threshold
    if thr is None:
        val_path = find_val_logits(weights)
        thr = coverage_threshold(val_path) if val_path else 0.0
    print(f"model {weights.parent.name}, threshold {thr:.4f}, device {device}")

    files = sorted(Path(args.folder).rglob("*.jpg"))
    assert files, f"no .jpg files in {args.folder}"
    rng = random.Random(args.seed)
    picked = rng.sample(files, min(args.n, len(files)))
    print(f"{len(picked)} random photos from {args.folder} ({len(files)} in total), seed {args.seed}\n")

    truth = {}
    if Path(args.metadata).exists():
        meta = pd.read_csv(args.metadata, dtype=str, keep_default_na=False)
        truth = dict(zip(meta["file"], meta["class"]))

    tf = build_transforms(train=False)
    rows, images = [], []
    for path in picked:
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        with torch.no_grad():
            probs = torch.softmax(model(tf(img).unsqueeze(0).to(device)).float(), 1)[0].cpu().numpy()
        k = int(probs.argmax())
        rows.append({"file": path.name, "true": truth.get(path.name, "-"), "pred": CLASSES[k],
                     "conf": float(probs[k]), "answered": bool(probs[k] >= thr)})
        images.append(img)

    df = pd.DataFrame(rows)
    df["correct"] = np.where(df["true"] == "-", "", np.where(df["true"] == df["pred"], "yes", "NO"))
    df["decision"] = np.where(df["answered"], "answer", "abstain")
    print(df[["file", "true", "pred", "conf", "correct", "decision"]].to_string(index=False, float_format="%.3f"))

    known = df[df["true"] != "-"]
    if len(known):
        ans = known[known["answered"]]
        acc_ans = f"{(ans['true'] == ans['pred']).mean():.2f}" if len(ans) else "n/a"
        print(f"\naccuracy on all {len(known)}: {(known['true'] == known['pred']).mean():.2f} | "
              f"answered {len(ans)}/{len(known)}, accuracy on answered: {acc_ans}")

    if args.grid:
        save_grid(images, df, args.grid)
        print(f"grid saved -> {args.grid}")


def save_grid(images, df, path, cell=260, cols=5):
    """Сетка фото с подписью: истинный класс, прогноз, уверенность. Красная рамка - ошибка."""
    rows_n = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows_n * (cell + 40)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (img, r) in enumerate(zip(images, df.itertuples())):
        x, y = (i % cols) * cell, (i // cols) * (cell + 40)
        thumb = img.copy()
        thumb.thumbnail((cell - 10, cell - 10))
        sheet.paste(thumb, (x + 5, y + 5))
        color = "red" if r.correct == "NO" else ("green" if r.correct == "yes" else "black")
        draw.rectangle([x + 2, y + 2, x + cell - 3, y + cell - 3], outline=color, width=3)
        draw.text((x + 5, y + cell), f"true {r.true} -> {r.pred} ({r.conf:.2f})", fill=color)
        draw.text((x + 5, y + cell + 15), r.decision, fill="black")
    sheet.save(path, quality=90)


if __name__ == "__main__":
    main()
