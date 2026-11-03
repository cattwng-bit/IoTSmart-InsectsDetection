from collections import Counter
from pathlib import Path
import yaml

ROOT = Path(r"C:\project2\software\datasets")
EXT = {".jpg", ".jpeg", ".png"}
for name in ("ant", "butterfly", "dragonfly"):
    d = ROOT / name
    print("=" * 40, name)
    ys = list(d.rglob("data.yaml"))
    if ys:
        base = ys[0].parent
        print("names:", yaml.safe_load(ys[0].read_text(encoding="utf-8")).get("names"))
        for sp in ("train", "valid", "test"):
            im, lb = base / sp / "images", base / sp / "labels"
            if im.exists():
                n = sum(f.suffix.lower() in EXT for f in im.iterdir())
                c = Counter()
                for f in lb.glob("*.txt"):
                    for l in f.read_text().splitlines():
                        if l.strip():
                            c[int(float(l.split()[0]))] += 1
                print(sp, "| anh:", n, "| bbox theo id:", dict(sorted(c.items())))
    else:
        c = Counter()
        for f in d.rglob("*"):
            if f.is_file():
                c[(str(f.parent.relative_to(d)), f.suffix.lower())] += 1
        for (folder, ext), n in sorted(c.items()):
            print(n, "|", folder, "|", ext)