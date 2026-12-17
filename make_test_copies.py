from pathlib import Path
import hashlib
from PIL import Image, ImageOps

SRC = Path("../test_set")            # оригиналы, не меняются
DST = Path("test_set")
MAX_SIDE = 2048

lines = []
for src in sorted(SRC.glob("*/*.jpg")):
    dst = DST / src.parent.name / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        icc = im.info.get("icc_profile")                 # цветовой профиль, чтобы цвета не поплыли
        im = ImageOps.exif_transpose(im).convert("RGB")  # учесть поворот из EXIF
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)  # уменьшить с сохранением пропорций
        im.save(dst, "JPEG", quality=90, icc_profile=icc)  # EXIF не передаём, поэтому он не сохраняется
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    lines.append(f"{h}  {dst.relative_to(DST.parent).as_posix()}")

(DST.parent / "test_set_sha256.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "files")