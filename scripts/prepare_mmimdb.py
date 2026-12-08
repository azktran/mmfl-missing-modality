"""Metadata MM-IMDb (chạy trên Kaggle, cần dataset eduardschipatecua/mmimdb hoặc bản gốc MM-IMDb).

Cấu trúc: <root>/split.json (train/dev/test) và <root>/dataset/<id>.json (genres, plot) + <id>.jpeg.
Quy ước (giống missing_aware_prompts): 23 thể loại; gộp dev vào train; chữ = đoạn plot đầu tiên;
bỏ phim không có thể loại nào trong 23 hoặc không có plot.
Nhãn chính (dùng chia client, Gap) = thể loại đầu tiên (theo thứ tự trong file json) thuộc 23 lớp.

  python scripts/prepare_mmimdb.py --root /kaggle/input/.../mmimdb --out data/mmimdb_meta
"""

import argparse
import json
from pathlib import Path

import numpy as np

GENRES = ["Drama", "Comedy", "Romance", "Thriller", "Crime", "Action", "Adventure", "Horror", "Documentary", "Mystery",
          "Sci-Fi", "Fantasy", "Family", "Biography", "War", "History", "Music", "Animation", "Musical", "Western",
          "Sport", "Short", "Film-Noir"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/mmimdb_meta")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((root / "split.json").read_text())
    gid = {g: i for i, g in enumerate(GENRES)}
    text, dropped = {}, 0
    for sp, ids in (("train", split["train"] + split.get("dev", [])), ("test", split["test"])):
        names, ys, yps = [], [], []
        for i in ids:
            f = root / "dataset" / f"{i}.json"
            if not f.exists():
                dropped += 1
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            gs = [g for g in d.get("genres", []) if g in gid]
            plot = d.get("plot") or []
            if not gs or not plot:
                dropped += 1
                continue
            y = np.zeros(len(GENRES), np.uint8)
            y[[gid[g] for g in gs]] = 1
            names.append(i)
            ys.append(y)
            yps.append(gid[gs[0]])
            text[i] = plot[0] if isinstance(plot, list) else plot
        np.save(out / f"{sp}_y.npy", np.stack(ys))
        np.save(out / f"{sp}_yprimary.npy", np.array(yps, np.int64))
        (out / f"{sp}_names.json").write_text(json.dumps(names))
        print(f"{sp}: {len(names)} phim, trung bình {np.stack(ys).sum(1).mean():.2f} thể loại/phim")
    (out / "text.json").write_text(json.dumps(text))
    (out / "classes.json").write_text(json.dumps(GENRES))
    print(f"bỏ {dropped} phim thiếu nhãn/chữ → {out}")


if __name__ == "__main__":
    main()
