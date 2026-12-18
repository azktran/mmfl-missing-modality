"""Chữ của UPMC Food-101 có chứa sẵn tên món (tức là đáp án) không?

Chữ của bộ này là tiêu đề trang web chứa ảnh, ví dụ "Mom's Maple-Apple Pie Recipe | Taste of Home". Script đếm:
  1. tỉ lệ mẫu mà chữ chứa đúng tên lớp của chính nó (khớp nguyên cụm, bỏ dấu gạch, không phân biệt hoa thường);
  2. tỉ lệ khớp lỏng: mọi từ trong tên lớp đều xuất hiện trong chữ, không cần liền nhau;
  3. độ chính xác của một "bộ phân loại" không học gì: chọn lớp có tên dài nhất xuất hiện trong chữ.
Mục 3 cho biết riêng việc dò tên món đã đoán đúng bao nhiêu, để so với 84,2% của mô hình chỉ dùng chữ.

  python scripts/fetch_upmc_metadata.py --out data/upmc_meta     # chỉ cần metadata, không cần ảnh
  python scripts/check_label_leak.py --meta data/upmc_meta [--out results/label_leak.json]
"""

import argparse
import html
import json
import re
from pathlib import Path


def norm(s):
    s = html.unescape(s).lower().replace("_", " ").replace("-", " ").replace("&", " and ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return " " + re.sub(r"\s+", " ", s).strip() + " "


def variants(cls):
    """Tên lớp và vài biến thể số ít / số nhiều đơn giản."""
    base = cls.replace("_", " ")
    out = {base}
    if base.endswith("s"):
        out.add(base[:-1])
    else:
        out.add(base + "s")
    if base.endswith("ies"):
        out.add(base[:-3] + "y")
    for v in list(out):  # viết liền: "cup cakes" -> "cupcakes", "hot dog" -> "hotdog"
        if " " in v:
            out.add(v.replace(" ", ""))
    return sorted(out, key=len, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/upmc_meta")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    meta = Path(a.meta)
    text = json.loads((meta / "text.json").read_text())
    classes = json.loads((meta / "classes.json").read_text())
    pats = {c: [re.compile(r" " + re.escape(v) + r" ") for v in variants(c)] for c in classes}
    words = {c: set(c.split("_")) for c in classes}  # khớp lỏng: mọi từ của tên lớp
    res = {}
    for sp in ("train", "test"):
        names = json.loads((meta / f"{sp}_names.json").read_text())
        exact = loose = guess_ok = guess_any = 0
        per_class = {c: [0, 0] for c in classes}
        for n in names:
            c = n[: n.rindex("_")]
            t = text[n]
            t = norm(t if isinstance(t, str) else " ".join(t))
            hit = any(p.search(t) for p in pats[c])
            exact += hit
            loose += words[c] <= set(t.split())
            per_class[c][0] += hit
            per_class[c][1] += 1
            found = [k for k in classes if any(p.search(t) for p in pats[k])]
            if found:
                guess_any += 1
                guess_ok += max(found, key=len) == c
        N = len(names)
        res[sp] = dict(n=N, exact=round(100 * exact / N, 1), loose=round(100 * loose / N, 1),
                       string_match_accuracy=round(100 * guess_ok / N, 1), any_class_name=round(100 * guess_any / N, 1))
        worst = sorted(per_class.items(), key=lambda kv: kv[1][0] / kv[1][1])[:5]
        best = sorted(per_class.items(), key=lambda kv: -kv[1][0] / kv[1][1])[:5]
        res[sp]["lowest_classes"] = {k: round(100 * v[0] / v[1], 1) for k, v in worst}
        res[sp]["highest_classes"] = {k: round(100 * v[0] / v[1], 1) for k, v in best}
        print(f"{sp:5} n={N}: chứa đúng tên lớp {res[sp]['exact']}% · khớp lỏng {res[sp]['loose']}% · "
              f"dò tên đoán đúng {res[sp]['string_match_accuracy']}% · có tên lớp nào đó {res[sp]['any_class_name']}%")
        print("      lớp ít khớp nhất:", res[sp]["lowest_classes"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
