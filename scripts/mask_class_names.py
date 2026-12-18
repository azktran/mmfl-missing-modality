"""Xoá tên món khỏi chữ của UPMC Food-101 để làm yếu chữ một cách "tự nhiên".

Thí nghiệm độ mạnh của chữ cũ thay chữ bằng chữ của lớp khác (nhân tạo). Ở đây chữ giữ nguyên, chỉ bỏ đi tên lớp
(và vài biến thể số ít, số nhiều, viết liền) mà scripts/check_label_leak.py cho thấy có mặt trong khoảng 76% mẫu.
Mọi tên lớp đều bị xoá khỏi mọi mẫu, không chỉ tên lớp của chính mẫu đó, để không để lại dấu vết nhãn.

  python scripts/mask_class_names.py --meta data/upmc_meta --out data/upmc_meta/text_masked.json
"""

import argparse
import json
import re
from pathlib import Path


def variants(cls):
    words = cls.split("_")
    base = r"[\s\-_]*".join(re.escape(w) for w in words)
    alts = {base}
    last = words[-1]
    stem = r"[\s\-_]*".join(re.escape(w) for w in words[:-1])
    sep = r"[\s\-_]*" if stem else ""
    if last.endswith("ies"):
        alts.add(stem + sep + re.escape(last[:-3]) + "y")
    if last.endswith("s"):
        alts.add(stem + sep + re.escape(last[:-1]))
    else:
        alts.add(stem + sep + re.escape(last) + "e?s")
    return alts


def build_pattern(classes):
    alts = sorted({v for c in classes for v in variants(c)}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(alts) + r")(?![a-z0-9])", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/upmc_meta")
    ap.add_argument("--out", default="data/upmc_meta/text_masked.json")
    ap.add_argument("--token", default="", help="chuỗi thay vào chỗ tên món (mặc định: xoá hẳn)")
    a = ap.parse_args()
    meta = Path(a.meta)
    text = json.loads((meta / "text.json").read_text())
    classes = json.loads((meta / "classes.json").read_text())
    pat = build_pattern(classes)
    out, changed = {}, 0
    for k, t in text.items():
        t = t if isinstance(t, str) else " ".join(t)  # giữ nguyên chữ gốc như lúc trích embedding, chỉ xoá tên món
        m = re.sub(r"\s+", " ", pat.sub(a.token, t)).strip()
        changed += m != t.strip()
        out[k] = m if m else "food"  # không để chữ rỗng
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print(f"đã sửa {changed}/{len(text)} mẫu ({100 * changed / len(text):.1f}%) → {a.out}")
    for k in list(text)[:3]:
        print("  ", text[k], "→", out[k])


if __name__ == "__main__":
    main()
