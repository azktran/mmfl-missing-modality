# Adding a Modality Mid-Training in Federated Learning: Who Gets Left Behind?

Trần Minh Đức, Nguyễn Vũ Trí Hùng, Lê Hoàng Minh, Trần Anh Sơn, Nguyễn Đức Thắng · Foreign Trade University, Hanoi

A federation trains an image model. Halfway through, some clients also get text. What happens to the clients that never do?

| Paper | Website | Poster | Dataset | Model weights | Replication guide |
|---|---|---|---|---|---|
| [PDF](paper/main.pdf) · [LaTeX](paper/) | [live page](https://claude.ai/artifact/KLxJcYyY8mUKz5bpUr23UL) · [source](website/) | [A0 PDF](poster/poster_A0.pdf) | [Hugging Face](https://huggingface.co/datasets/azkhaizio/mmfl-food101-missing-splits) | [Hugging Face](https://huggingface.co/azkhaizio/mmfl-adapter-food101) | [REPRODUCE.md](REPRODUCE.md) (Vietnamese) |

## Findings

Image-only accuracy on UPMC Food-101, 80% of clients gain text at round 25 (scenario N3, mean of 3 seeds):

| Way of adding text | Round 24 | Round 26 | Round 50 |
|---|---|---|---|
| **Retrain**: start again with both inputs | 68.0 | 34.5 | 67.0 |
| **Naive**: keep the model, attach a randomly initialised text adapter | 67.9 | 66.7 | 65.3 |
| **AD-extend**: the new adapter starts as the identity, with modality dropout | 68.0 | 67.4 | **68.1** |

- Retraining roughly halves image-only performance right after the switch, on both datasets.
- Naive extension leaves image-only clients behind on Food-101 when most clients adopt text. This does not happen on MM-IMDb.
- The effect follows the label information in the text: 76% of the Food-101 texts contain the dish name. Removing the names shrinks the advantage of AD-extend from 2.8 to 0.6 points.
- Clients that miss a modality act as natural dropout. At 50% missing, dropout is the useful component, not the adapter.
- No method narrows the gap of about 22 points between clients with and without text.

## Setup

| | |
|---|---|
| Datasets | [UPMC Food-101](https://visiir.isir.upmc.fr/explore): 101 classes, 67,972 train and 22,716 test pairs. [MM-IMDb](https://github.com/johnarevalo/gmu-mmimdb): 23 genres, multi-label |
| Encoder | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), frozen, embeddings computed once |
| Model | per-modality residual adapter 512→64→512, mask, fusion layer 1026→256, linear head; 421,093 trainable parameters |
| Federation | 10 simulated clients, all in every round, FedAvg, 50 rounds, 1 local epoch; Dirichlet label split, α = 0.5 (also 0.1, 1.0 and IID) |
| Optimiser | Adam, learning rate 0.003, batch size 64 |
| Modality dropout | p = 0.5 on Food-101, 0.3 on MM-IMDb |
| Tuning | learning rate from {3e-4, 1e-3, 3e-3}, p from {0.1, 0.3, 0.5}, on a 10% validation split (K2, seed 0) |
| Scenarios | K0–K8: some clients miss a modality for the whole run. N1, N2, N3: text arrives at round 25 at 50, 20, 80% of clients |
| Seeds | 0, 1, 2 |
| Hardware | Kaggle, 2×T4; about one minute per run, 235 runs |

Every setting is in [`configs/`](configs/); `configs/exp/<scenario>.yaml` overrides `configs/default.yaml`. The learning rate and dropout rate above are passed with `--set`.

## Replicate

```bash
git clone https://github.com/azktran/mmfl-missing-modality
cd mmfl-missing-modality
pip install -r requirements.txt -r requirements-dev.txt && pip install -e .     # Python 3.10 or newer
python -m pytest -q                                                              # 53 tests, CPU is enough
```

**On Kaggle (recommended).** Open [`notebooks/kaggle_full_pipeline.ipynb`](notebooks/kaggle_full_pipeline.ipynb), add the UPMC Food-101 images as input, turn on GPU T4 x2 and Internet, and choose Run All. It takes about 5 to 6 hours.

**By hand (Food-101):**

```bash
python scripts/fetch_upmc_metadata.py --out data/upmc_meta                 # labels and text
python scripts/extract_embeddings.py --images <images folder> --meta data/upmc_meta --out feats    # needs a GPU
python scripts/prepare_data.py --labels feats/train_y.npy --scenarios configs/exp/*.yaml           # client partitions
python scripts/run_plan.py --feats feats --rq tune --out results/new/runs.jsonl
python scripts/choose_hparams.py results/new/runs.jsonl                    # expected: train.lr=0.003 method.p_drop=0.5
python scripts/run_plan.py --feats feats --skip_rq tune --set train.lr=0.003 method.p_drop=0.5 --out results/new/runs.jsonl
python scripts/make_table.py results/new/runs.jsonl --outdir results/new/tables
python scripts/make_figures.py results/new/runs.jsonl --outdir results/new/figures
```

One run: `python scripts/run_experiment.py --feats feats --config configs/exp/N3.yaml --set method.name=ad_extend train.lr=0.003 method.p_drop=0.5 seed=0 -v`

Write new results to a new file, as above. `run_plan.py` skips runs that are already in the output file, and `results/runs.jsonl` holds ours.

| Experiment | Notebook | Runs | Our results |
|---|---|---|---|
| Food-101, all scenarios | `kaggle_full_pipeline.ipynb` | 122 | `results/runs.jsonl` |
| MM-IMDb | `kaggle_mmimdb.ipynb` | 44 | `results/mmimdb/runs.jsonl` |
| Text strength | `kaggle_text_strength.ipynb` | 48 | `results/text_strength/runs.jsonl` |
| Dish names removed | `kaggle_text_leak.ipynb` | 15 | `results/text_leak/summary.md`, [log](https://huggingface.co/datasets/azkhaizio/mmfl-food101-missing-splits/blob/main/runs/food101_names_removed.jsonl) |
| MM-IMDb, single modality | `kaggle_mmimdb_unimodal.ipynb` | 6 | `results/mmimdb/unimodal_summary.md`, [log](https://huggingface.co/datasets/azkhaizio/mmfl-food101-missing-splits/blob/main/runs/mmimdb_unimodal.jsonl) |

The exact client partitions of all 12 Food-101 scenarios are in `results/splits_food101.zip`. The hashes of our embeddings are in `results/feats_food101.sha256`. [REPRODUCE.md](REPRODUCE.md) covers MM-IMDb, determinism and how to check your numbers.

## Data and weights on Hugging Face

- **[Dataset](https://huggingface.co/datasets/azkhaizio/mmfl-food101-missing-splits)**: the partitions of all 12 Food-101 scenarios, CLIP embeddings of the 90,688 pairs, and the logs of all 235 runs. Original images and texts are not redistributed.
- **[Model weights](https://huggingface.co/azkhaizio/mmfl-adapter-food101)**: seven models (seed 0), each about 1.7 MB or less. Retrained for release on 2×T4, they match the scores in `results/runs.jsonl` exactly.

[`notebooks/kaggle_export_hf.ipynb`](notebooks/kaggle_export_hf.ipynb) builds and uploads both.

## Code layout

| Path | Content |
|---|---|
| `src/mmfl/fl/simulator.py` | sequential federated simulator, modality-aware aggregation |
| `src/mmfl/models/reference.py` | residual adapters, fusion model, modality dropout, prototype baseline |
| `src/mmfl/methods/registry.py` | every method as a set of options on the same simulator |
| `src/mmfl/data/` | embeddings, client partitions, modality schedule |
| `scripts/`, `notebooks/` | data preparation, runs, tables, figures |
| `docs/` | design notes and result reports (Vietnamese) |

## Citation

```bibtex
@misc{tran2026adding,
  title  = {Adding a Modality Mid-Training in Federated Learning: Who Gets Left Behind?},
  author = {Trần, Minh Đức and Nguyễn, Vũ Trí Hùng and Lê, Hoàng Minh and Trần, Anh Sơn and Nguyễn, Đức Thắng},
  year   = {2026},
  note   = {Course project, Foreign Trade University},
  url    = {https://github.com/azktran/mmfl-missing-modality}
}
```

## References

- McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017. [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
- Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Wang et al. Recipe Recognition with Large Multimodal Food Dataset. ICME Workshops 2015.
- Arevalo et al. Gated Multimodal Units for Information Fusion. ICLR Workshop 2017. [arXiv:1702.01992](https://arxiv.org/abs/1702.01992)
- Li et al. Federated Optimization in Heterogeneous Networks. MLSys 2020. [arXiv:1812.06127](https://arxiv.org/abs/1812.06127)
- Bao et al. Multimodal Federated Learning with Missing Modality via Prototype Mask and Contrast. 2023. [arXiv:2312.13508](https://arxiv.org/abs/2312.13508)
- Tran and Shah. 3FM: Multi-modal Meta-learning for Federated Tasks. 2023. [arXiv:2312.10179](https://arxiv.org/abs/2312.10179)

The full list is in [`paper/refs.bib`](paper/refs.bib). The PmcmFL-style and Meta-Adapter baselines are our own simplified versions, not the authors' code.

## Licence and AI use

Code: [MIT](LICENSE). The datasets keep their own terms. Most of the code and part of the text were written with an AI assistant and checked by the authors.
