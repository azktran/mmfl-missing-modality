"""Chuẩn bị (và tải lên) phần Artifacts của đề tài trên HuggingFace: dataset repo + model repo.

  # 1) cách chia client + log các lần chạy + (nếu có) embedding CLIP → thư mục dataset
  python scripts/export_hf.py dataset --splits data/splits --feats feats --out hf/dataset
  # 2) train lại các model chính, SO với kết quả đã công bố rồi lưu trọng số → thư mục model
  python scripts/export_hf.py models --feats feats --out hf/models
  # 3) tải lên (token HF quyền write đặt trong biến môi trường HF_TOKEN)
  python scripts/export_hf.py upload --out hf --account <tài-khoản-hoặc-tổ-chức>
"""
import argparse
import json
import os
import shutil
from pathlib import Path

GITHUB = "https://github.com/azktran/mmfl-missing-modality"
TITLE = "Adding a Modality Mid-Training in Federated Learning: Who Gets Left Behind?"
DATASET_REPO, MODEL_REPO = "mmfl-food101-missing-splits", "mmfl-adapter-food101"
SETS = {"train.lr": 0.003, "method.p_drop": 0.5}
# (kịch bản, tên trong code, tên trong bài)
MODELS = [("N3", "ad_extend", "AD-extend"), ("N3", "naive", "Naive"), ("N3", "retrain", "Retrain"),
          ("N1", "ad_extend", "AD-extend"), ("K2", "adapter", "AD"),
          ("K2", "adapter_noadapter", "Dropout only"), ("K2", "fedavg", "FedAvg-0")]
BIBTEX = """@misc{tran2026adding,
  title  = {Adding a Modality Mid-Training in Federated Learning: Who Gets Left Behind?},
  author = {Trần, Minh Đức and Nguyễn, Vũ Trí Hùng and Lê, Hoàng Minh and Trần, Anh Sơn and Nguyễn, Đức Thắng},
  year   = {2026},
  note   = {Course project, Foreign Trade University},
  url    = {https://github.com/azktran/mmfl-missing-modality}
}"""

DATASET_CARD = """---
pretty_name: Client partitions for adding a modality mid-training (UPMC Food-101)
license: other
language: [en]
tags: [federated-learning, multimodal, missing-modality, clip]
---
# Client partitions, run logs and CLIP features

Companion data for *{title}* ([code]({github})).

| Path | Content |
|---|---|
| `splits/<scenario>/seed<k>.json` | validation indices, the training indices of each of the 10 clients, the missing modality of each client, and the round from which it has text (`text_from_round`; `null` = never) |
| `metadata/train_names.json`, `metadata/test_names.json` | UPMC Food-101 image name for every index, so the partitions can be used with the original images |
| `metadata/classes.json` | the 101 class names, in label order |
| `runs/*.jsonl` | one line per training run, with per-round accuracy |
{feat_row}
Scenarios: K0-K8 (some clients miss a modality for the whole run) and N1-N3 (all clients start with images only; 50 / 20 / 80% of
them gain text at round 25). Three seeds each. The partitions use label skew (Dirichlet, alpha = 0.5 unless the scenario changes it).

## Source data and licence
The images and texts are **not** in this repository. They belong to
[UPMC Food-101](https://visiir.isir.upmc.fr/explore) (Wang et al., 2015); obtain them from the original source and follow its terms.
The partitions and logs may be used freely with citation.

## Known issue
76% of the UPMC Food-101 texts contain the name of the dish, and matching names alone predicts 75% of the test labels. Text on
this dataset is therefore stronger than it would be in most applications.

## Citation
```bibtex
{bib}
```
"""

MODEL_CARD = """---
license: mit
library_name: pytorch
tags: [federated-learning, multimodal, missing-modality, clip, adapter]
datasets: [{account}/{dataset}]
base_model: openai/clip-vit-base-patch32
---
# Fusion models trained with federated learning on UPMC Food-101

Shared models after 50 rounds (seed 0) from *{title}* ([code]({github})). Input: L2-normalised CLIP ViT-B/32 embeddings of an
image and of a text, 512 numbers each, plus a mask saying which of the two is present. Output: 101 dish classes.
CLIP itself is frozen and is not included.

| Folder | Scenario | Method | Full | Image only | Text only |
|---|---|---|---|---|---|
{rows}

Accuracy (%) on the 22,716 test pairs, for these exact weights. The paper reports means over three seeds.

## Use
```python
import json, torch
from safetensors.torch import load_file
from mmfl.models.reference import AdapterFusion   # pip install git+{github}

d = "N3_ad_extend"
cfg = json.load(open(f"{{d}}/config.json"))
model = AdapterFusion(**cfg["model"])
model.load_state_dict(load_file(f"{{d}}/model.safetensors"))
logits = model(img, txt, mask)   # [N,512], [N,512], [N,2]; mask [1,0] = image only
```

## Limits
Trained in a simulation with 10 clients, on one food dataset whose text often names the dish. Accuracy with only an image is
about 25 points lower than with both inputs. For research, not for production use.

## Citation
```bibtex
{bib}
```
"""


def published(root="results/runs.jsonl"):
    out = {}
    for line in Path(root).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["eval_on"] == "test":
            out[(r["scenario"], r["method"], r["seed"])] = r["final"]
    return out


def do_dataset(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(a.splits, out / "splits", dirs_exist_ok=True)
    (out / "metadata").mkdir(exist_ok=True)
    for n in ("train_names.json", "test_names.json", "classes.json"):
        shutil.copy2(Path(a.meta) / n, out / "metadata" / n)
    (out / "runs").mkdir(exist_ok=True)
    for src, name in [("results/runs.jsonl", "food101.jsonl"), ("results/mmimdb/runs.jsonl", "mmimdb.jsonl"),
                      ("results/mmimdb/runs_unimodal.jsonl", "mmimdb_unimodal.jsonl"),
                      ("results/text_strength/runs.jsonl", "food101_text_strength.jsonl"),
                      ("results/text_leak/runs.jsonl", "food101_names_removed.jsonl")]:
        if Path(src).exists():
            shutil.copy2(src, out / "runs" / name)
        else:
            print("THIẾU log:", src)
    row = ""
    if a.feats:
        shutil.copytree(a.feats, out / "clip_features", dirs_exist_ok=True,
                        ignore=lambda d, names: [n for n in names if not n.endswith((".npy", ".json"))])
        row = "| `clip_features/*.npy` | CLIP ViT-B/32 embeddings (float16, L2-normalised) and labels for all 90,688 pairs |\n"
    (out / "README.md").write_text(DATASET_CARD.format(title=TITLE, github=GITHUB, bib=BIBTEX, feat_row=row), encoding="utf-8")
    print("dataset:", out, sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) // 2**20, "MB")


def do_models(a):
    from safetensors.torch import save_file

    from mmfl.models.reference import count_params
    from mmfl.runner import load_data, pick_device, run_one

    out, ref, rows, bad = Path(a.out), published(), [], []
    train, test = load_data(a.feats, a.meta, subsample=a.subsample)
    for sc, m, paper in MODELS:
        d = out / f"{sc}_{m}"
        d.mkdir(parents=True, exist_ok=True)
        info = {}

        def keep(model, d=d, info=info):
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, d / "model.safetensors")
            info.update(num_classes=model.head.out_features, use_adapters=model.use_adapters, params=count_params(model))

        sets = {**SETS, "method.name": m, "seed": 0, **({"fl.rounds": a.rounds} if a.rounds else {})}
        res = run_one(f"configs/exp/{sc}.yaml", sets, train, test, pick_device(), splits_dir=a.splits, on_final=keep)
        got = {k: v["acc"] for k, v in res["final"].items()}
        want = {k: v["acc"] for k, v in ref[(sc, m, 0)].items()}
        diff = max(abs(got[k] - want[k]) for k in want)
        print(f"{sc} {m}: {got} | lệch tối đa so với bản công bố: {diff:.3f} điểm", flush=True)
        if diff > a.tol:
            bad.append((sc, m, round(diff, 2)))
        n = info.pop("params")
        (d / "config.json").write_text(json.dumps({
            "model": info, "trainable_params": n, "scenario": sc, "method": m, "method_in_paper": paper, "seed": 0,
            "rounds": res["rounds"], "lr": SETS["train.lr"], "p_drop": SETS["method.p_drop"], "encoder": "openai/clip-vit-base-patch32",
            "test_accuracy": got, "synthetic": res["synthetic"]}, indent=2), encoding="utf-8")
        rows.append(f"| `{sc}_{m}` | {sc} | {paper} | {got['full']:.1f} | {got['image_only']:.1f} | {got['text_only']:.1f} |")
    if bad:
        raise SystemExit(f"KHÔNG tạo model card: lệch quá {a.tol} điểm so với bản công bố: {bad}")
    (out / "README.md").write_text(MODEL_CARD.format(title=TITLE, github=GITHUB, bib=BIBTEX, rows="\n".join(rows),
                                                     account=a.account, dataset=DATASET_REPO), encoding="utf-8")
    print("models:", out)


def do_upload(a):
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Chưa có HF_TOKEN trong biến môi trường")
    api = HfApi(token=token)
    account = a.account or api.whoami()["name"]
    card = Path(a.out) / "models" / "README.md"
    card.write_text(card.read_text(encoding="utf-8").replace("[HF_ACCOUNT/", f"[{account}/"), encoding="utf-8")
    for sub, repo, kind in [("dataset", DATASET_REPO, "dataset"), ("models", MODEL_REPO, "model")]:
        rid = f"{account}/{repo}"
        api.create_repo(rid, repo_type=kind, exist_ok=True, private=not a.public)
        api.upload_folder(repo_id=rid, repo_type=kind, folder_path=str(Path(a.out) / sub))
        print("đã tải lên:", f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{rid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["dataset", "models", "upload"])
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--meta", default="data/upmc_meta")
    ap.add_argument("--feats", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--account", default=None)
    ap.add_argument("--public", action="store_true", help="tạo repo công khai (mặc định: riêng tư)")
    ap.add_argument("--tol", type=float, default=0.5, help="lệch tối đa cho phép so với results/runs.jsonl (điểm)")
    ap.add_argument("--rounds", type=int, default=None, help="chỉ để thử code")
    ap.add_argument("--subsample", type=float, default=1.0, help="chỉ để thử code với embedding giả")
    a = ap.parse_args()
    if a.action != "upload":
        a.account = a.account or "HF_ACCOUNT"
    {"dataset": do_dataset, "models": do_models, "upload": do_upload}[a.action](a)


if __name__ == "__main__":
    main()
