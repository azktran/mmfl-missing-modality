"""Tính lại CHỈ embedding chữ (CLIP ViT-B/32) từ một file chữ khác, giữ nguyên embedding ảnh và nhãn.

Dùng cho thí nghiệm xoá tên món: ảnh không đổi nên không cần ảnh gốc, chỉ cần metadata và bộ feats cũ.
Thứ tự mẫu theo {split}_names.json, giống hệt extract_embeddings.py, nên embedding mới khớp từng dòng với feats cũ.

  python scripts/encode_text_only.py --feats feats --meta data/upmc_meta --text data/upmc_meta/text_masked.json --out feats_masked
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from extract_embeddings import HFClip, l2norm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="thư mục feats gốc (lấy ảnh, nhãn)")
    ap.add_argument("--meta", default="data/upmc_meta")
    ap.add_argument("--text", required=True, help="file JSON tên mẫu → chữ mới")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch_size", type=int, default=512)
    a = ap.parse_args()
    src, out, meta = Path(a.feats), Path(a.out), Path(a.meta)
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():  # chép mọi thứ trừ embedding chữ
        if f.is_file() and not f.name.endswith("_txt.npy"):
            shutil.copy2(f, out / f.name)
    text = json.loads(Path(a.text).read_text())
    enc = HFClip(a.model)
    for sp in ("train", "test"):
        names = json.loads((meta / f"{sp}_names.json").read_text())
        n_old = np.load(src / f"{sp}_txt.npy", mmap_mode="r").shape[0]
        assert n_old == len(names), f"{sp}: feats có {n_old} dòng, names có {len(names)}"
        texts = [text[n] if isinstance(text[n], str) else " ".join(text[n]) for n in names]
        chunks = [enc.encode_texts(texts[i:i + a.batch_size]) for i in range(0, len(texts), a.batch_size)]
        txt = l2norm(np.concatenate(chunks)).astype(np.float16)
        np.save(out / f"{sp}_txt.npy", txt)
        old = np.load(src / f"{sp}_txt.npy").astype(np.float32)
        cos = float((old * txt.astype(np.float32)).sum(1).mean())
        print(f"{sp}: {len(names)} mẫu → {out}/{sp}_txt.npy · cosine trung bình với chữ gốc {cos:.3f}")


if __name__ == "__main__":
    main()
