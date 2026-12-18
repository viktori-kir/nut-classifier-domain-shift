"""E1: замена фона (background randomisation) для обучающих картинок.

Объект вырезается по маске (masks_320, rembg U2-Net), масштабируется
и вклеивается на случайный фон: текстура DTD или синтетический фон
(однотонный, градиент, шум). Затем, отдельно, ухудшение разрешения
(уменьшить и увеличить обратно), как записано в E1 в README.
Цвет уже аугментируется в build_transforms (ColorJitter).

Используется только для train. Val и test не трогаем.

Проверка глазами (локально, из папки репозитория):
    python bg_augment.py --preview 4
    -> ../bg_preview.jpg: оригинал / результат, по 4 картинки на источник
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


class BackgroundRandomizer:
    def __init__(self, mask_root, bg_root, p=0.8, p_synthetic=0.3,
                 obj_scale=(0.3, 0.9), max_upscale=2.5, canvas=320,
                 p_lowres=0.3, lowres_scale=(0.25, 0.7), min_fg=0.001):
        self.mask_root = Path(mask_root)
        self.bg_paths = sorted(Path(bg_root).rglob("*.jpg"))
        assert self.bg_paths, f"no background images in {bg_root}"
        self.p = p                        # доля картинок с заменой фона; остальные идут как есть
        self.p_synthetic = p_synthetic    # среди замен: доля синтетических фонов (остальное DTD)
        self.obj_scale = obj_scale        # длинная сторона объекта / сторона холста
        self.max_upscale = max_upscale    # не раздувать мелкий объект больше чем в 2.5 раза (будет мыло)
        self.canvas = canvas
        self.p_lowres = p_lowres          # доля картинок с пониженным разрешением
        self.lowres_scale = lowres_scale
        self.min_fg = min_fg              # маска почти пустая -> фон не меняем

    def mask_path(self, rel_path):
        return (self.mask_root / rel_path).with_suffix(".png")

    # ---------- фоны ----------
    def texture(self, rng):
        """Случайный квадратный кусок случайной картинки DTD."""
        with Image.open(rng.choice(self.bg_paths)) as im:
            bg = im.convert("RGB")
        c = self.canvas
        k = rng.uniform(1.0, 2.0) * c / min(bg.size)          # масштаб текстуры тоже случайный
        bg = bg.resize((max(c, round(bg.width * k)), max(c, round(bg.height * k))), Image.BILINEAR)
        x, y = rng.randint(0, bg.width - c), rng.randint(0, bg.height - c)
        return bg.crop((x, y, x + c, y + c))

    def synthetic(self, rng):
        """Однотонный, градиент или шум. Цвета случайные."""
        c = self.canvas
        npr = np.random.default_rng(rng.getrandbits(32))      # numpy-генератор от того же random
        col1, col2 = npr.integers(0, 256, 3), npr.integers(0, 256, 3)
        kind = rng.choice(["solid", "gradient", "noise"])
        if kind == "solid":
            arr = np.broadcast_to(col1, (c, c, 3)).astype(np.float32)
        elif kind == "gradient":
            t = np.linspace(0, 1, c, dtype=np.float32)[:, None, None]
            arr = (1 - t) * col1 + t * col2                     # сверху вниз
            arr = np.broadcast_to(arr, (c, c, 3))
            if rng.random() < 0.5:
                arr = arr.transpose(1, 0, 2)                    # слева направо
        else:
            arr = col1 + npr.normal(0, rng.uniform(10, 50), (c, c, 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # ---------- вклейка ----------
    def paste(self, img, mask, rng):
        a = np.asarray(mask)
        ys, xs = np.nonzero(a > 127)
        if len(xs) < self.min_fg * a.size:
            return None
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)    # рамка объекта
        obj, m = img.crop(box), mask.crop(box)

        c = self.canvas
        side = rng.uniform(*self.obj_scale) * c
        side = min(side, self.max_upscale * max(obj.size))
        k = side / max(obj.size)
        size = (max(1, round(obj.width * k)), max(1, round(obj.height * k)))
        obj = obj.resize(size, Image.BICUBIC)
        m = m.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1))   # мягкий край

        # центр объекта - в средней половине холста: дальше RandomResizedCrop
        # режет 50-100% площади и не должен отрезать объект целиком
        def pos(length):
            lo, hi = max(length / 2, 0.25 * c), min(c - length / 2, 0.75 * c)
            centre = rng.uniform(lo, hi) if lo <= hi else c / 2
            return int(round(centre - length / 2))

        bg = self.synthetic(rng) if rng.random() < self.p_synthetic else self.texture(rng)
        bg.paste(obj, (pos(size[0]), pos(size[1])), m)
        return bg

    def lowres(self, img, rng):
        """Уменьшить и увеличить обратно: имитация мелкого объекта, снятого издалека."""
        k = rng.uniform(*self.lowres_scale)
        small = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.BILINEAR)
        return small.resize(img.size, Image.BILINEAR)

    def __call__(self, img, rel_path, rng=random):
        if rng.random() < self.p:
            with Image.open(self.mask_path(rel_path)) as m:
                mask = m.convert("L")
            if mask.size != img.size:
                mask = mask.resize(img.size, Image.BILINEAR)
            out = self.paste(img, mask, rng)
            if out is not None:
                img = out
        if rng.random() < self.p_lowres:
            img = self.lowres(img, rng)
        return img


def preview(n, splits="splits.csv", data="../train_320", masks="../masks_320",
            bgs="../dtd_320", out="../bg_preview.jpg", seed=0):
    import pandas as pd
    df = pd.read_csv(splits, keep_default_na=False)
    df = df[df["split"] == "train"]
    rows = df.groupby("source", group_keys=False).apply(lambda g: g.sample(n, random_state=seed))
    aug = BackgroundRandomizer(masks, bgs, p=1.0)              # в превью меняем фон всегда
    rng = random.Random(seed)
    w = 160
    sheet = Image.new("RGB", (len(rows) * w, 2 * w), "white")
    for k, rel in enumerate(rows["path"]):
        with Image.open(Path(data) / rel) as im:
            img = im.convert("RGB")
        for r, pic in enumerate((img, aug(img, rel, rng))):
            pic = pic.copy()
            pic.thumbnail((w, w))
            sheet.paste(pic, (k * w, r * w))
    sheet.save(out, quality=90)
    print(f"saved {out}: {len(rows)} images (top: original, bottom: augmented)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, default=4, help="картинок на источник")
    preview(ap.parse_args().preview)
