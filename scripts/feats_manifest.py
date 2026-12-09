"""Ghi / kiểm tra mã băm SHA-256 của thư mục embedding, để chắc mọi máy dùng CÙNG một bộ embedding.

  python scripts/feats_manifest.py feats --write  results/feats_food101.sha256    # người trích embedding chạy
  python scripts/feats_manifest.py feats --check  results/feats_food101.sha256    # người khác kiểm tra sau khi tải
"""
import argparse
import hashlib
import sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feats")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write")
    g.add_argument("--check")
    a = ap.parse_args()
    root = Path(a.feats)
    files = sorted(p for p in root.iterdir() if p.suffix in {".npy", ".json", ".txt"} and p.is_file())
    if a.write:
        Path(a.write).write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
        print(f"đã ghi {len(files)} mã băm vào {a.write}")
        return
    want = dict(reversed(line.split()) for line in Path(a.check).read_text().splitlines() if line.strip())
    bad = 0
    for name, h in sorted(want.items()):
        p = root / name
        ok = p.exists() and sha(p) == h
        bad += not ok
        print(("OK   " if ok else "SAI  ") + name)
    print("KHỚP HOÀN TOÀN" if not bad else f"{bad} file không khớp")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
