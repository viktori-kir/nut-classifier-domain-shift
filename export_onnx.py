"""Экспорт модели в ONNX для Android-приложения + проверка, что ONNX = PyTorch.

    pip install onnx onnxscript onnxruntime
    python export_onnx.py --weights weights/resnet18_s0_bg/best.pt

Пишет в android_export/:
    nut_model.onnx     модель: вход "input" (1, 3, 224, 224) float32, выход "logits" (1, 8)
    model_meta.json    классы, нормализация, размер входа, порог (95% покрытия на val), имя прогона
    reference.json     вероятности PyTorch для нескольких тестовых фото - для проверки в приложении
Оба файла .onnx и .json кладутся в app/src/main/assets/ Android-проекта.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image

from demo import coverage_threshold, find_val_logits
from models import build_model
from nutdata import CLASSES, MEAN, STD, build_transforms

REFERENCE_FILES = ["almond_kernel_001.jpg", "walnut_shell_001.jpg", "hazelnut_kernel_002.jpg",
                   "raisin_dark_010.jpg", "fig_018.jpg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="android_export")
    ap.add_argument("--test-root", default="test_set")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    weights = Path(args.weights)
    ckpt = torch.load(weights, map_location="cpu")
    model = build_model(ckpt["model_name"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # 1) экспорт: фиксированный вход 1x3x224x224, как после build_transforms(train=False)
    onnx_path = out / "nut_model.onnx"
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["input"], output_names=["logits"],
                      dynamo=True, external_data=False)          # одним файлом, без отдельного .data
    print(f"exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # 2) проверка: ONNX Runtime и PyTorch дают одинаковые вероятности на тестовых фото
    sess = ort.InferenceSession(str(onnx_path))
    tf = build_transforms(train=False)
    files = {p.name: p for p in Path(args.test_root).glob("*/*.jpg")}
    ref, max_diff = [], 0.0
    for name in REFERENCE_FILES:
        with Image.open(files[name]) as im:
            x = tf(im.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p_torch = torch.softmax(model(x), 1)[0].numpy()
        z = sess.run(["logits"], {"input": x.numpy()})[0][0]
        p_onnx = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        max_diff = max(max_diff, float(np.abs(p_torch - p_onnx).max()))
        k = int(p_torch.argmax())
        ref.append({"file": name, "pred": CLASSES[k], "conf": round(float(p_torch[k]), 4),
                    "probs": [round(float(v), 4) for v in p_torch]})
        print(f"{name}: torch {CLASSES[k]} {p_torch[k]:.4f} | onnx {CLASSES[int(p_onnx.argmax())]} {p_onnx.max():.4f}")
    print(f"max |p_torch - p_onnx| = {max_diff:.2e}")
    assert max_diff < 1e-4, "ONNX differs from PyTorch"

    # 3) метаданные для приложения
    val = find_val_logits(weights)
    meta = {"run": weights.parent.name, "classes": CLASSES, "mean": MEAN, "std": STD, "size": 224,
            "threshold": coverage_threshold(val) if val else 0.0,
            "threshold_rule": "95% coverage on validation (amended H4)"}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (out / "reference.json").write_text(json.dumps(ref, indent=2))
    print(f"threshold {meta['threshold']:.4f}; -> {out}/model_meta.json, {out}/reference.json")


if __name__ == "__main__":
    main()
