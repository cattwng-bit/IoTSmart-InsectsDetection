import random, shutil
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\project2\software\datasets")
DST = ROOT / "insects7_yolo"
NAMES = ["mosquito", "fly", "cockroach", "ant", "bee", "butterfly", "dragonfly"]
CAP = {"train": 1000, "valid": 250, "test": 150}   # toi da so anh moi nguon / tap
EXT = {".jpg", ".jpeg", ".png", ".webp"}
random.seed(0)

# (thu muc nguon, {id trong nguon: id lop dich})
SOURCES = [
    ("fly_mos_yolo", {0: 0, 1: 1}),
    ("cockroach_yolo", {0: 2}),
    ("ant_yolo", {0: 3}),
    ("bee_yolo", {0: 4}),
    ("butterfly", {0: 5}),
    ("dragonfly_yolo", {0: 6}),
]

inst = {sp: Counter() for sp in CAP}
imgs = Counter()
for src, idmap in SOURCES:
    d = ROOT / src
    if not d.exists():
        print("BO QUA (chua co):", src)
        continue
    for sp in CAP:
        im_dir, lb_dir = d / sp / "images", d / sp / "labels"
        if not im_dir.exists():
            continue
        files = sorted(f for f in im_dir.iterdir() if f.suffix.lower() in EXT)
        if len(files) > CAP[sp]:
            files = sorted(random.sample(files, CAP[sp]))
        (DST / sp / "images").mkdir(parents=True, exist_ok=True)
        (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
        for f in files:
            name = f"{src}__{f.name}"
            shutil.copy2(f, DST / sp / "images" / name)
            lbl = lb_dir / (f.stem + ".txt")
            out = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) == 5 and int(float(p[0])) in idmap:
                        c = idmap[int(float(p[0]))]
                        out.append(f"{c} " + " ".join(p[1:]))
                        inst[sp][NAMES[c]] += 1
            (DST / sp / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(out))
            imgs[(src, sp)] += 1

yaml = f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n"
yaml += "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
(DST / "data.yaml").write_text(yaml, encoding="utf-8")

print("\nSo anh moi nguon:")
for (src, sp), n in sorted(imgs.items()):
    print(" ", src, sp, n)
print("\nSo bbox moi lop:")
for sp in CAP:
    print(" ", sp, {n: inst[sp][n] for n in NAMES})