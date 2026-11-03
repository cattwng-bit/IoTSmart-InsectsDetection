import hashlib, random, re, shutil
from collections import Counter
from pathlib import Path

SRC = Path(r"C:\project2\software\datasets\fly\FLY_MOS_Dataset")
DST = Path(r"C:\project2\software\datasets\fly_mos_yolo")
EXT = {".jpg", ".jpeg", ".png", ".webp"}
ID_MAP = {1: 0, 0: 1, 2: 1, 3: 1}   # id goc -> moi (0 mosquito, 1 fly)
NAMES = {0: "mosquito", 1: "fly"}
BG_FRACTION = 0.5                   # giu 50% anh nen
random.seed(0)

# 1. doc anh + nhan, bo anh trung noi dung
seen, items = set(), []
for f in sorted(SRC.iterdir()):
    t = f.with_suffix(".txt")
    if f.suffix.lower() not in EXT or not t.exists():
        continue
    h = hashlib.md5(f.read_bytes()).hexdigest()
    if h in seen:
        continue
    seen.add(h)
    rows = []
    for l in t.read_text().splitlines():
        p = l.split()
        if len(p) == 5:
            rows.append(f"{ID_MAP[int(float(p[0]))]} " + " ".join(p[1:]))
    items.append((f, rows))
print("anh sau khi bo trung:", len(items))

# 2. giam bot anh nen
bg = [x for x in items if not x[1]]
fg = [x for x in items if x[1]]
random.shuffle(bg)
items = fg + bg[: int(len(bg) * BG_FRACTION)]

# 3. gom nhom (cung chuoi anh) roi chia 70/20/10
groups = {}
for it in items:
    groups.setdefault(re.sub(r"\s*\(\d+\)$", "", it[0].stem), []).append(it)
keys = list(groups)
random.shuffle(keys)
n = len(items)
target = {"train": 0.7 * n, "valid": 0.2 * n, "test": 0.1 * n}
cur = {s: 0 for s in target}
split_of = {}
for k in sorted(keys, key=lambda k: -len(groups[k])):
    sp = max(target, key=lambda s: target[s] - cur[s])
    split_of[k] = sp
    cur[sp] += len(groups[k])

# 4. ghi ra
stats = {s: Counter() for s in target}
i = 0
for k, its in groups.items():
    sp = split_of[k]
    for f, rows in its:
        (DST / sp / "images").mkdir(parents=True, exist_ok=True)
        (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
        name = f"flymos_{i:05d}"
        i += 1
        shutil.copy2(f, DST / sp / "images" / (name + f.suffix.lower()))
        (DST / sp / "labels" / (name + ".txt")).write_text("\n".join(rows))
        stats[sp]["anh"] += 1
        if not rows:
            stats[sp]["nen"] += 1
        for r in rows:
            stats[sp][NAMES[int(r.split()[0])]] += 1

(DST / "data.yaml").write_text(
    f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
    "names:\n  0: mosquito\n  1: fly\n", encoding="utf-8")
for s, c in stats.items():
    print(s, dict(c))