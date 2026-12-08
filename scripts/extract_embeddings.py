"""Tính embedding CLIP ViT-B/32 (OpenAI) cho ảnh + chữ UPMC Food-101, MỘT lần (D4/I2).

Cần GPU + Internet → chạy trên Kaggle (xem notebooks/kaggle_full_pipeline.ipynb).
Thứ tự mẫu theo data/upmc_meta/{train,test}_names.json (sinh bởi fetch_upmc_metadata.py), nên nhãn
trùng khớp tuyệt đối với file chia client.

  python scripts/fetch_upmc_metadata.py --out data/upmc_meta
  python scripts/extract_embeddings.py --images /kaggle/input/.../images --meta data/upmc_meta --out feats

Đầu ra: feats/{split}_img.npy, {split}_txt.npy (float16, L2, [N, 512]), {split}_y.npy, classes.json.
Ảnh hỏng/thiếu: embedding ảnh = vector 0 và ghi tên vào feats/{split}_bad_images.txt (không bỏ mẫu,
để giữ đúng chỉ số so với file chia client).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


class HFClip:
    """CLIP thật (transformers, openai/clip-vit-base-patch32)."""

    def __init__(self, name="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.proc = CLIPProcessor.from_pretrained(name)

    def encode_images(self, pil_images):
        with self.torch.no_grad():
            x = self.proc(images=pil_images, return_tensors="pt")["pixel_values"].to(self.device)
            x = x.half() if self.device == "cuda" else x
            # tự chiếu thay vì get_image_features: chạy được trên mọi phiên bản transformers
            out = self.model.vision_model(pixel_values=x)
            return _as_array(self.model.visual_projection(out.pooler_output))

    def encode_texts(self, texts):
        with self.torch.no_grad():
            x = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
            out = self.model.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"])
            return _as_array(self.model.text_projection(out.pooler_output))


def _as_array(out):
    """transformers bản cũ trả tensor; bản mới có thể trả object có pooler_output/image_embeds."""
    if not hasattr(out, "float"):
        for k in ("image_embeds", "text_embeds", "pooler_output"):
            if getattr(out, k, None) is not None:
                out = getattr(out, k)
                break
    return out.float().cpu().numpy()


def l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def extract(names, texts, image_path, encoder, batch_size=256, load_image=None, log=print, threads=8):
    """names: tên file; texts: chữ tương ứng; image_path(name) → đường dẫn. Trả về (img, txt, bad)."""
    if load_image is None:
        from PIL import Image

        def load_image(p):
            return Image.open(p).convert("RGB")

    from concurrent.futures import ThreadPoolExecutor

    def safe_load(n):
        try:
            return load_image(image_path(n))
        except Exception:  # noqa: BLE001 — ảnh hỏng: ghi lại, không dừng cả lượt
            return None

    pool = ThreadPoolExecutor(max_workers=threads)  # đọc/giải nén ảnh song song: thường là nút thắt
    img_out, txt_out, bad = [], [], []
    for s in range(0, len(names), batch_size):
        chunk = names[s:s + batch_size]
        loaded = list(pool.map(safe_load, chunk))
        ok = [j for j, im in enumerate(loaded) if im is not None]
        ims = [loaded[j] for j in ok]
        bad += [chunk[j] for j, im in enumerate(loaded) if im is None]
        e = np.zeros((len(chunk), 512), dtype=np.float32)
        if ims:
            e[ok] = encoder.encode_images(ims)
        img_out.append(e)
        txt_out.append(encoder.encode_texts([texts[s + j] for j in range(len(chunk))]))
        if (s // batch_size) % 20 == 0:
            log(f"  {min(s + batch_size, len(names))}/{len(names)}")
    img = np.concatenate(img_out)
    nz = np.linalg.norm(img, axis=1) > 0
    img[nz] = l2norm(img[nz])
    txt = l2norm(np.concatenate(txt_out))
    return img.astype(np.float16), txt.astype(np.float16), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="thư mục chứa train/ và test/ (mỗi lớp một thư mục con)")
    ap.add_argument("--meta", default="data/upmc_meta")
    ap.add_argument("--out", default="feats")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N mẫu đầu mỗi tập (thử nhanh)")
    ap.add_argument("--layout", default="food101", choices=["food101", "mmimdb"],
                    help="food101: <images>/<split>/<lớp>/<tên>; mmimdb: <images>/<tên>.jpeg")
    a = ap.parse_args()

    meta, out = Path(a.meta), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = json.loads((meta / "text.json").read_text())
    enc = HFClip(a.model)
    for sp in ("train", "test"):
        names = json.loads((meta / f"{sp}_names.json").read_text())
        y = np.load(meta / f"{sp}_y.npy")
        if a.limit:
            names, y = names[: a.limit], y[: a.limit]
        texts = [t if isinstance(t, str) else " ".join(t) for t in (text[n] for n in names)]
        if a.layout == "mmimdb":
            def path_of(n):
                return Path(a.images) / f"{n}.jpeg"
        else:
            def path_of(n, sp=sp):
                return Path(a.images) / sp / n[: n.rindex("_")] / n
        img, txt, bad = extract(names, texts, path_of, enc, a.batch_size)
        np.save(out / f"{sp}_img.npy", img)
        np.save(out / f"{sp}_txt.npy", txt)
        np.save(out / f"{sp}_y.npy", y)
        if (meta / f"{sp}_yprimary.npy").exists():  # nhiều nhãn: nhãn chính để chia client
            yp = np.load(meta / f"{sp}_yprimary.npy")
            np.save(out / f"{sp}_yprimary.npy", yp[: a.limit] if a.limit else yp)
        (out / f"{sp}_bad_images.txt").write_text("\n".join(bad))
        print(f"{sp}: {len(names)} mẫu, {len(bad)} ảnh hỏng")
    shutil.copy(meta / "classes.json", out / "classes.json")


if __name__ == "__main__":
    main()
