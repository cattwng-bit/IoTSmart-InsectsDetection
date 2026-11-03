from pathlib import Path
from collections import Counter
import yaml

ROOT = Path(r"C:\project2\software\datasets")
EXT = (".jpg", ".jpeg", ".png")

for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    print("=" * 50, d.name)
    yamls = list(d.rglob("data.yaml"))
    if not yamls:
        print("khong thay data.yaml")
        continue
    base = yamls[0].parent
    cfg = yaml.safe_load(yamls[0].read_text(encoding="utf-8"))
    print("names:", cfg.get("names"))
    for split in ("train", "valid", "val", "test"):
        imgs, lbls = base / split / "images", base / split / "labels"
        if not imgs.exists():
            continue
        n_img = sum(1 for f in imgs.iterdir() if f.suffix.lower() in EXT)
        c = Counter()
        for f in lbls.glob("*.txt"):
            for line in f.read_text().splitlines():
                if line.strip():
                    c[int(line.split()[0])] += 1
        print(split, "| anh:", n_img, "| bbox theo id lop:", dict(sorted(c.items())))