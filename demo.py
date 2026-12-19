"""Демо: классификация новых фото одной командой.

    python demo.py photo1.jpg [photo2.jpg ...] --weights weights/resnet18_s0_bg/best.pt

Для каждого фото печатает 3 самых вероятных класса и решение:
отвечать или воздержаться (selective prediction, как в H4).

Порог уверенности по умолчанию считается так же, как в дополнении к H4:
порог, при котором на val отвечаем на 95% картинок. Для этого нужны
val_logits.npy того же прогона (ищутся рядом с best.pt или в outputs/<run>/).
Свой порог: --threshold 0.9. Без отказа: --threshold 0.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from models import build_model
from nutdata import CLASSES, build_transforms

TARGET_COVERAGE = 0.95      # то же значение, что в analyze.py (H4, дополнение)


def coverage_threshold(val_logits_path, coverage=TARGET_COVERAGE):
    """Порог уверенности, при котором на val отвечаем на долю coverage картинок."""
    z = np.load(val_logits_path)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return float(np.quantile(p.max(1), 1 - coverage))


def find_val_logits(weights):
    """val_logits.npy рядом с best.pt или в outputs/<имя прогона>/."""
    for cand in (weights.parent / "val_logits.npy", Path("outputs") / weights.parent.name / "val_logits.npy"):
        if cand.exists():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", help="пути к фото")
    ap.add_argument("--weights", required=True, help="best.pt одного прогона")
    ap.add_argument("--threshold", type=float, default=None,
                    help="порог уверенности; по умолчанию - 95%% покрытия на val этого прогона")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Path(args.weights)
    ckpt = torch.load(weights, map_location=device)
    model = build_model(ckpt["model_name"], len(CLASSES), pretrained=False)   # веса из best.pt
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    thr, source = args.threshold, "--threshold"
    if thr is None:
        val_path = find_val_logits(weights)
        if val_path is None:
            thr, source = 0.0, "no val_logits.npy found, abstention off"
        else:
            thr, source = coverage_threshold(val_path), f"95% val coverage ({val_path})"
    print(f"model {weights.parent.name} ({ckpt['model_name']}, epoch {ckpt['epoch']}) on {device}")
    print(f"threshold {thr:.4f}  [{source}]\n")

    tf = build_transforms(train=False)           # то же, что для val и test: Resize 224 + CenterCrop
    for path in args.images:
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")   # фото с телефона: учесть поворот из EXIF
        with torch.no_grad():
            probs = torch.softmax(model(tf(img).unsqueeze(0).to(device)).float(), 1)[0].cpu().numpy()
        top = np.argsort(-probs)[:3]
        conf = probs[top[0]]
        decision = f"ANSWER: {CLASSES[top[0]]}" if conf >= thr else "ABSTAIN (not sure)"
        print(f"{path}")
        print("   " + "   ".join(f"{CLASSES[k]} {probs[k]:.3f}" for k in top))
        print(f"   confidence {conf:.3f} -> {decision}\n")


if __name__ == "__main__":
    main()
