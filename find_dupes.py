from collections import defaultdict
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(r"C:\project2\software\datasets\insects7_yolo")
EXT = {".jpg", ".jpeg", ".png", ".webp"}

def dhash(p):
    im = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

H, names, split = [], [], []
for sp in ("train", "valid", "test"):
    for f in sorted((ROOT / sp / "images").iterdir()):
        if f.suffix.lower() in EXT:
            H.append(dhash(f)); names.append(f.name); split.append(sp)
H, split = np.array(H), np.array(split)
src = np.array([n.split("__")[0] for n in names])
tr = np.where(split == "train")[0]
print("tong anh:", len(names))

for sp in ("valid", "test"):
    cnt = defaultdict(lambda: [0, 0])
    for i in np.where(split == sp)[0]:
        dup = ((H[tr] != H[i]).sum(axis=1)).min() <= 5
        cnt[src[i]][0] += 1
        cnt[src[i]][1] += int(dup)
    print(sp)
    for s, (n, k) in sorted(cnt.items()):
        print("  ", s, "| anh:", n, "| giong anh train:", k)

within = defaultdict(int)
for a in range(len(tr)):
    near = np.where((H[tr] != H[tr[a]]).sum(axis=1) <= 5)[0]
    if len(near) > 1 and a == near.min():
        within[src[tr[a]]] += len(near) - 1
print("anh trung nhau ngay trong train:", dict(within))