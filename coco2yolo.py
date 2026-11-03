import json, random, shutil
from pathlib import Path
from PIL import Image

SRC = Path(r"C:\project2\software\datasets\bee")
DST = Path(r"C:\project2\software\datasets\bee_yolo")
CLASS_NAME = "bee"
EXT = {".jpg", ".jpeg", ".png"}
random.seed(0)

# 1. tim anh theo ten file
imgs = {}
for f in SRC.rglob("*"):
    if f.suffix.lower() in EXT:
        imgs.setdefault(f.name, f)
print("so anh tim thay:", len(imgs))

# 2. tim cac file COCO json
coco = []
for j in SRC.rglob("*.json"):
    try:
        d = json.loads(j.read_text(encoding="utf-8"))
    except Exception:
        continue
    if isinstance(d, dict) and "images" in d and "annotations" in d:
        coco.append((j, d))
print("file COCO:", [str(j.relative_to(SRC)) for j, _ in coco])
if not coco:
    raise SystemExit("Khong thay file COCO json")

def split_of(path, jpath):
    names = [p.lower() for p in path.relative_to(SRC).parts] + [jpath.stem.lower()]
    for key, out in (("train", "train"), ("valid", "valid"), ("val", "valid"), ("test", "test")):
        if any(key in n for n in names):
            return out
    r = random.random()
    return "train" if r < 0.8 else "valid" if r < 0.9 else "test"

# 3. chuyen doi
counts, n_box, missing = {}, 0, 0
for jpath, d in coco:
    print("categories:", [c.get("name") for c in d.get("categories", [])])
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    for im in d["images"]:
        src = imgs.get(Path(im["file_name"]).name)
        if src is None:
            missing += 1
            continue
        w, h = im.get("width"), im.get("height")
        if not w or not h:
            w, h = Image.open(src).size
        sp = split_of(src, jpath)
        (DST / sp / "images").mkdir(parents=True, exist_ok=True)
        (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, DST / sp / "images" / src.name)
        lines = []
        for a in anns.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            if bw <= 0 or bh <= 0:
                continue
            cx = min(max((x + bw / 2) / w, 0), 1)
            cy = min(max((y + bh / 2) / h, 0), 1)
            nw, nh = min(bw / w, 1), min(bh / h, 1)
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (DST / sp / "labels" / (src.stem + ".txt")).write_text("\n".join(lines))
        counts[sp] = counts.get(sp, 0) + 1
        n_box += len(lines)

(DST / "data.yaml").write_text(
    f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
    f"names:\n  0: {CLASS_NAME}\n", encoding="utf-8")
print("anh theo tap:", counts, "| tong bbox:", n_box, "| anh khong tim thay:", missing)