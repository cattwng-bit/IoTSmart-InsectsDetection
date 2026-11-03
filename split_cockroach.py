import random, shutil
from pathlib import Path

SRC = Path(r"C:\project2\software\datasets\cockroach\train")
DST = Path(r"C:\project2\software\datasets\cockroach_yolo")
EXT = {".jpg", ".jpeg", ".png"}
random.seed(0)

groups = {}
for img in (SRC / "images").iterdir():
    if img.suffix.lower() in EXT:
        groups.setdefault(img.name.split("_jpg.rf.")[0], []).append(img)

keys = sorted(groups)
random.shuffle(keys)
n_test, n_val = round(len(keys) * 0.1), round(len(keys) * 0.2)
split = {k: ("test" if i < n_test else "valid" if i < n_test + n_val else "train")
         for i, k in enumerate(keys)}

counts = {"train": 0, "valid": 0, "test": 0}
for k, files in groups.items():
    sp = split[k]
    use = files if sp == "train" else sorted(files)[:1]
    for img in use:
        (DST / sp / "images").mkdir(parents=True, exist_ok=True)
        (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, DST / sp / "images" / img.name)
        lbl = SRC / "labels" / (img.stem + ".txt")
        (DST / sp / "labels" / lbl.name).write_text(lbl.read_text() if lbl.exists() else "")
        counts[sp] += 1

(DST / "data.yaml").write_text(
    f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
    "names:\n  0: cockroach\n", encoding="utf-8")
print("so nhom anh goc:", len(keys), "| anh theo tap:", counts)