"""Готовит фоны для E1 из Describable Textures Dataset (DTD).

Cimpoi et al., "Describing Textures in the Wild", CVPR 2014.
https://www.robots.ox.ac.uk/~vgg/data/dtd/ - для исследовательских целей.
В репозиторий DTD не кладём: только этот скрипт и ссылку в README.

Берём все 47 категорий, без отбора: категории НЕ подбираются
под фоны тестовых фото (это было бы подглядыванием в тест).

Запуск (локально, из папки репозитория):
    python prepare_dtd.py
1) скачивает DTD через torchvision в ../dtd_raw (~600 МБ);
   если не скачалось - скачайте dtd-r1.0.1.tar.gz с сайта вручную
   и распакуйте в ../dtd_raw, потом запустите снова;
2) уменьшает картинки (короткая сторона 320) в ../dtd_320;
3) пакует ../dtd_320.zip - его на Drive рядом с train_320.zip.
"""
import shutil
from pathlib import Path

from PIL import Image

RAW, DST, SIDE = Path("../dtd_raw"), Path("../dtd_320"), 320


def main():
    files = sorted(RAW.rglob("images/*/*.jpg"))
    if not files:
        from torchvision.datasets import DTD
        DTD(str(RAW), download=True)            # скачивает и распаковывает архив целиком
        files = sorted(RAW.rglob("images/*/*.jpg"))
    print(f"{len(files)} DTD images")           # ожидается 5640 = 47 категорий x 120
    for i, src in enumerate(files):
        dst = DST / src.parent.name / src.name  # <категория>/<файл>.jpg
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            k = SIDE / min(im.size)
            if k < 1:
                im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
            im.save(dst, quality=90)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(files)}")
    shutil.make_archive(str(DST), "zip", DST)
    print(f"saved {DST}.zip")


if __name__ == "__main__":
    main()
