import random, re
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw

SRC = Path(r"C:\project2\software\datasets\ant")
DST = Path(r"C:\project2\software\datasets\ant_yolo")
CHK = DST.parent / "check_ant"
BLOCK = 20          # so anh lien tiep gom thanh 1 doan
random.seed(0)

groups = {}
for orig in ("Train", "Test"):
    for img in sorted((SRC / orig / "images").glob("*.png")):
        num = int(re.search(r"(\d+)$", img.stem).group(1))
        bb = SRC / orig / "bboxes" / f"bbox{num}.txt"
        if bb.exists():
            groups.setdefault((orig, num // BLOCK), []).append((img, bb, num))

n = sum(len(v) for v in groups.values())
target = {"train": 0.7 * n, "valid": 0.2 * n, "test": 0.1 * n}
cur = {s: 0 for s in target}
split_of = {}
keys = list(groups)
random.shuffle(keys)
for k in sorted(keys, key=lambda k: -len(groups[k])):
    sp = max(target, key=lambda s: target[s] - cur[s])
    split_of[k] = sp
    cur[sp] += len(groups[k])

stats = {s: Counter() for s in target}
out_of_range, done = 0, []
for k, its in groups.items():
    sp = split_of[k]
    (DST / sp / "images").mkdir(parents=True, exist_ok=True)
    (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
    for img, bb, num in its:
        im = Image.open(img).convert("RGB")
        w, h = im.size
        name = f"ant_{k[0].lower()}_{num}"
        lines = []
        for row in bb.read_text().splitlines():
            p = row.split()
            if len(p) != 4:
                continue
            x1, y1, x2, y2 = map(float, p)
            if x2 > w or y2 > h:
                out_of_range += 1
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} "
                         f"{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        im.save(DST / sp / "images" / (name + ".jpg"), quality=95)
        (DST / sp / "labels" / (name + ".txt")).write_text("\n".join(lines))
        stats[sp]["anh"] += 1
        stats[sp]["bbox"] += len(lines)
        done.append((sp, name))

(DST / "data.yaml").write_text(
    f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\n"
    "test: test/images\nnames:\n  0: ant\n", encoding="utf-8")

CHK.mkdir(exist_ok=True)
for sp, name in random.sample([d for d in done if d[0] == "train"], 6):
    im = Image.open(DST / sp / "images" / (name + ".jpg"))
    w, h = im.size
    dr = ImageDraw.Draw(im)
    for l in (DST / sp / "labels" / (name + ".txt")).read_text().splitlines():
        _, cx, cy, bw, bh = map(float, l.split())
        dr.rectangle([(cx - bw/2) * w, (cy - bh/2) * h, (cx + bw/2) * w, (cy + bh/2) * h],
                     outline="red", width=3)
    im.save(CHK / (name + ".jpg"))

print("so doan:", len(groups), "| khung vuot kich thuoc anh:", out_of_range)
for s, c in stats.items():
    print(s, dict(c))
print("mo thu muc kiem tra:", CHK)