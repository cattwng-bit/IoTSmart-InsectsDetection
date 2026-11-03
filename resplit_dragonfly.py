import random, re, shutil
from collections import Counter
from pathlib import Path

SRC = Path(r"C:\project2\software\datasets\dragonfly")
DST = Path(r"C:\project2\software\datasets\dragonfly_yolo")
CLASS_NAME = "dragonfly"
BLOCK = 25                      # so khung lien tiep trong 1 doan
EXT = {".jpg", ".jpeg", ".png"}
random.seed(0)

groups, ids = {}, Counter()
for sp in ("train", "valid", "test"):
    im = SRC / sp / "images"
    if not im.exists():
        continue
    for f in im.iterdir():
        if f.suffix.lower() not in EXT:
            continue
        lbl = SRC / sp / "labels" / (f.stem + ".txt")
        rows = ([l.split() for l in lbl.read_text().splitlines() if l.strip()]
                if lbl.exists() else [])
        for r in rows:
            ids[int(float(r[0]))] += 1
        m = re.match(r"^(.*?)(\d+)_(?:jpg|jpeg|png)\.rf\.", f.name)
        key = (m.group(1), int(m.group(2)) // BLOCK) if m else (f.stem, 0)
        groups.setdefault(key, []).append((f, rows))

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
for k, its in groups.items():
    sp = split_of[k]
    for f, rows in its:
        (DST / sp / "images").mkdir(parents=True, exist_ok=True)
        (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, DST / sp / "images" / f.name)
        out = ["0 " + " ".join(r[1:]) for r in rows]
        (DST / sp / "labels" / (f.stem + ".txt")).write_text("\n".join(out))
        stats[sp]["anh"] += 1
        stats[sp]["bbox"] += len(out)

(DST / "data.yaml").write_text(
    f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
    f"names:\n  0: {CLASS_NAME}\n", encoding="utf-8")
print("id lop trong du lieu goc:", dict(ids))
print("so doan:", len(groups))
for s, c in stats.items():
    print(s, dict(c))