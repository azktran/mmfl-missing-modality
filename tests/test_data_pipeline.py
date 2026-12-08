import importlib.util
from pathlib import Path

import numpy as np

from mmfl.data.splits import client_modalities, load_split, make_split, save_split, split_stats
from mmfl.utils.config import load_config

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("extract", ROOT / "scripts" / "extract_embeddings.py")
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

LABELS = np.random.default_rng(0).integers(0, 101, 5000)


def test_split_disjoint_and_complete(tmp_path):
    cfg = load_config(ROOT / "configs/exp/K2.yaml")
    s = make_split(cfg, LABELS, seed=0)
    all_idx = s["val_indices"] + [i for c in s["clients"] for i in c["indices"]]
    assert sorted(all_idx) == list(range(len(LABELS)))          # không mất, không trùng
    assert abs(len(s["val_indices"]) - 500) < 60                 # 10% validation
    assert sum(1 for c in s["clients"] if c["missing"]) == 5     # 50% của 10 client
    save_split(s, tmp_path / "x.json")
    assert load_split(tmp_path / "x.json") == s
    assert make_split(cfg, LABELS, seed=0) == s                  # tái lập được


def test_missing_text_client_never_has_text():
    s = make_split(load_config(ROOT / "configs/exp/K2.yaml"), LABELS, seed=1)
    for c in s["clients"]:
        if "text" in c["missing"]:
            assert client_modalities(c, 999) == (True, False)
        else:
            assert client_modalities(c, 0) == (True, True)


def test_new_modality_schedule_N1():
    s = make_split(load_config(ROOT / "configs/exp/N1.yaml"), LABELS, seed=0)
    assert all(not c["missing"] for c in s["clients"])
    assert all(client_modalities(c, 24) == (True, False) for c in s["clients"])  # trước T0: chỉ ảnh
    with_text = [c for c in s["clients"] if client_modalities(c, 25)[1]]
    assert len(with_text) == 5                                                   # q = 50%


def test_small_alpha_gives_no_empty_client():
    s = make_split(load_config(ROOT / "configs/exp/K6.yaml"), LABELS, seed=0)   # α = 0.1
    st = split_stats(s, LABELS, 101)
    assert st["n_min"] >= 10


class FakeClip:
    def encode_images(self, imgs):
        return np.ones((len(imgs), 512)) * 3

    def encode_texts(self, texts):
        return np.arange(len(texts) * 512, dtype=float).reshape(len(texts), 512) + 1


def test_extract_with_fake_encoder_and_bad_image():
    names = [f"pho_{i}.jpg" for i in range(5)]

    def load(p):
        if str(p).endswith("pho_3.jpg"):
            raise OSError("hỏng")
        return object()

    img, txt, bad = ext.extract(names, [f"t{i}" for i in range(5)], lambda n: n, FakeClip(),
                                batch_size=2, load_image=load, log=lambda *a: None)
    assert img.shape == (5, 512) and img.dtype == np.float16
    assert bad == ["pho_3.jpg"] and float(np.abs(img[3].astype(float)).sum()) == 0
    assert np.allclose(np.linalg.norm(img[[0, 1, 2, 4]].astype(float), axis=1), 1, atol=1e-2)
    assert np.allclose(np.linalg.norm(txt.astype(float), axis=1), 1, atol=1e-2)
