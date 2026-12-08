"""Tính embedding CLIP cho ảnh và chữ MỘT lần, lưu ra .npy (nhiệm vụ D4).

Cần GPU + Internet (tải trọng số CLIP từ HuggingFace) → chạy trên Colab/Kaggle, rồi tải thư mục kết quả về.

Đầu vào: file CSV mỗi dòng "đường_dẫn_ảnh,văn_bản,nhãn" (UPMC Food-101: texts/train_titles.csv và
texts/test_titles.csv — KIỂM TRA lại thứ tự cột khi tải dữ liệu về, rồi sửa COLS nếu khác).

  python scripts/extract_embeddings.py --csv texts/train_titles.csv --images images/train --split train --out feats
  python scripts/extract_embeddings.py --csv texts/test_titles.csv  --images images/test  --split test  --out feats

Đầu ra: feats/{split}_img.npy, {split}_txt.npy (float16, đã chuẩn hoá L2, [N, 512]),
        feats/{split}_y.npy (int64), feats/classes.json. Dòng i của ba file là cùng một mẫu.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

COLS = {"image": 0, "text": 1, "label": 2}


def read_rows(csv_path, images_root):
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or r[0] in {"image", "image_path"}:  # bỏ dòng tiêu đề nếu có
                continue
            img = Path(images_root) / r[COLS["label"]] / r[COLS["image"]]
            rows.append((img, r[COLS["text"]], r[COLS["label"]]))
    return rows


class HFClip:
    """Bộ mã hoá CLIP thật (transformers). Chỉ khởi tạo trên máy có Internet."""

    def __init__(self, name="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    def encode_images(self, pil_images):
        with self.torch.no_grad():
            x = self.proc(images=pil_images, return_tensors="pt").to(self.device)
            return self.model.get_image_features(**x).float().cpu().numpy()

    def encode_texts(self, texts):
        with self.torch.no_grad():
            x = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
            return self.model.get_text_features(**x).float().cpu().numpy()


def l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def extract(rows, encoder, batch_size=256, load_image=None):
    """Trả về (img [N,D], txt [N,D], y [N], classes). load_image(path) → PIL.Image (đổi được khi test)."""
    if load_image is None:
        from PIL import Image

        def load_image(p):
            return Image.open(p).convert("RGB")

    classes = sorted({r[2] for r in rows})
    cid = {c: i for i, c in enumerate(classes)}
    img_out, txt_out = [], []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        img_out.append(encoder.encode_images([load_image(r[0]) for r in chunk]))
        txt_out.append(encoder.encode_texts([r[1] for r in chunk]))
        print(f"  {min(i + batch_size, len(rows))}/{len(rows)}", end="\r")
    img = l2norm(np.concatenate(img_out)).astype(np.float16)
    txt = l2norm(np.concatenate(txt_out)).astype(np.float16)
    y = np.array([cid[r[2]] for r in rows], dtype=np.int64)
    return img, txt, y, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--out", default="feats")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch_size", type=int, default=256)
    a = ap.parse_args()

    rows = read_rows(a.csv, a.images)
    img, txt, y, classes = extract(rows, HFClip(a.model), a.batch_size)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{a.split}_img.npy", img)
    np.save(out / f"{a.split}_txt.npy", txt)
    np.save(out / f"{a.split}_y.npy", y)
    (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
    print(f"\nXong: {len(y)} mẫu, {len(classes)} lớp → {out}")


if __name__ == "__main__":
    main()
