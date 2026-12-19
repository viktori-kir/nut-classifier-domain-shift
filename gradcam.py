"""Grad-CAM: на какие области фото опирается модель (exploratory, post-hoc).

Тест здесь не оценивается заново: модели и предсказания те же, мы только
смотрим, какие пиксели повлияли на уже сделанный прогноз.

1) Галерея: фото из размеченной галереи ошибок, рядом карты двух моделей.
    python gradcam.py gallery --weights weights/resnet18_s0/best.pt weights/resnet18_s0_bg/best.pt
    -> results/gradcam_gallery.png

2) Доля «внимания» на объекте по всем 401 тестовым фото (нужен rembg, как в make_masks.py):
    python gradcam.py object-share --weights weights/resnet18_s0/best.pt weights/resnet18_s0_bg/best.pt
    -> results/gradcam_object_share.csv и сводка в консоли

Grad-CAM (Selvaraju et al., 2017): берём карты признаков A_k последнего свёрточного слоя
и градиенты оценки класса по ним; вес канала = средний градиент по пространству;
карта = ReLU(сумма весов * A_k), растянутая до 224x224.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models import build_model
from nutdata import CLASSES, build_transforms

TF = build_transforms(train=False)                  # то же, что в predict.py: Resize 224 + CenterCrop + Normalize
VIEW = transforms.Compose(TF.transforms[:2])        # только Resize + CenterCrop: то, что модель «видит», без нормализации


def load(weights):
    ckpt = torch.load(weights, map_location="cpu")
    model = build_model(ckpt["model_name"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.eval(), Path(weights).parent.name


def target_layer(model):
    """Последний свёрточный блок: layer4 у ResNet-18, четвёртый conv-блок у SimpleCNN."""
    return model.backbone[7] if hasattr(model, "backbone") else model.features[-1]


def gradcam(model, x, cls=None):
    """Возвращает (карта 224x224 в [0,1], класс, вероятности). cls=None -> предсказанный класс."""
    store = {}
    layer = target_layer(model)
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        logits = model(x)
        probs = torch.softmax(logits, 1)[0].detach()
        cls = int(probs.argmax()) if cls is None else cls
        model.zero_grad()
        logits[0, cls].backward()
    finally:
        h1.remove()
        h2.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)               # вес канала: средний градиент
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))           # (1, 1, h, w)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.detach().numpy(), cls, probs.numpy()


def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def gallery(args, models):
    labels = pd.read_csv(args.causes, dtype=str, keep_default_na=False)
    labels = labels[labels["cause"].str.strip() != ""]
    pick = labels.groupby("cause", group_keys=False).head(args.per_cause).reset_index(drop=True)
    files = {p.name: p for p in Path(args.test_root).glob("*/*.jpg")}

    fig, axes = plt.subplots(len(pick), 1 + len(models), figsize=(3 * (1 + len(models)), 3 * len(pick)), squeeze=False)
    for r, row in pick.iterrows():
        img = open_rgb(files[row["file"]])
        view, x = VIEW(img), TF(img).unsqueeze(0)
        axes[r, 0].imshow(view)
        axes[r, 0].set_title(f"true: {row['class']}\ncause: {row['cause']}", fontsize=8)
        for c, (model, name) in enumerate(models, start=1):
            cam, k, probs = gradcam(model, x)
            axes[r, c].imshow(view)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45)
            ok = "OK" if CLASSES[k] == row["class"] else "wrong"
            axes[r, c].set_title(f"{name}\n{CLASSES[k]} ({probs[k]:.2f}) {ok}", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Grad-CAM for the predicted class (red = most influential regions)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = Path(args.results) / "gradcam_gallery.png"
    fig.savefig(out, dpi=100)
    print(f"gallery -> {out}")


def object_share(args, models):
    """Какая доля карты Grad-CAM лежит на объекте (маска rembg) - для каждой модели и каждого фото."""
    from rembg import new_session, remove
    session = new_session("u2net")
    meta = pd.read_csv(args.metadata, dtype=str, keep_default_na=False)
    files = {p.name: p for p in Path(args.test_root).glob("*/*.jpg")}
    rows = []
    for i, r in meta.iterrows():
        img = open_rgb(files[r["file"]])
        view, x = VIEW(img), TF(img).unsqueeze(0)
        mask = np.asarray(remove(view, session=session, only_mask=True), dtype=np.float32) / 255 > 0.5
        row = {"file": r["file"], "class": r["class"], "session": r["session"], "object_area": mask.mean()}
        for model, name in models:
            cam, k, _ = gradcam(model, x)
            row[f"share_{name}"] = cam[mask].sum() / max(cam.sum(), 1e-8)
            row[f"pred_{name}"] = CLASSES[k]
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(meta)}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.results) / "gradcam_object_share.csv"
    df.to_csv(out, index=False)

    # сводка: средняя доля внимания на объекте; парная разность двух моделей, bootstrap по сессиям
    names = [n for _, n in models]
    print(f"\nobject covers on average {df['object_area'].mean():.3f} of the 224x224 view")
    for n in names:
        print(f"{n}: mean Grad-CAM share on object {df[f'share_{n}'].mean():.3f}")
    if len(names) == 2:
        d = (df[f"share_{names[1]}"] - df[f"share_{names[0]}"]).to_numpy()
        sess = df["session"].to_numpy()
        uniq = np.unique(sess)
        idx = {s: np.where(sess == s)[0] for s in uniq}
        rng = np.random.default_rng(0)
        boots = [d[np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])].mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"{names[1]} - {names[0]}: {d.mean():+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] (bootstrap over sessions)")
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gallery", "object-share"])
    ap.add_argument("--weights", nargs="+", required=True, help="один или несколько best.pt")
    ap.add_argument("--causes", default="results/failure_causes_resnet18_s0.csv")
    ap.add_argument("--per-cause", type=int, default=3)
    ap.add_argument("--metadata", default="metadata.csv")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    ms = [load(w) for w in a.weights]
    gallery(a, ms) if a.mode == "gallery" else object_share(a, ms)
