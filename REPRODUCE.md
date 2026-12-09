# Tái lập toàn bộ thí nghiệm

Có ba đợt chạy, ra đúng 214 lần chạy trong bài. Mỗi đợt có một notebook Kaggle riêng; cũng có thể chạy tay trên máy có GPU.

| Đợt | Notebook | Số lần chạy | Dataset cần gắn | Kết quả | Thời gian (Kaggle 2×T4) |
|---|---|---|---|---|---|
| 1 · Food-101 (bài chính) | `notebooks/kaggle_full_pipeline.ipynb` | 122 | UPMC-Food101 (Gianmarco) | `results/runs.jsonl` | trích embedding 30–60 phút + chạy 4–5 giờ |
| 2 · MM-IMDb (lặp lại) | `notebooks/kaggle_mmimdb.ipynb` | 44 | `eduardschipatecua/mmimdb` | `results/mmimdb/runs.jsonl` | khoảng 1–1,5 giờ |
| 3 · Độ mạnh của chữ | `notebooks/kaggle_text_strength.ipynb` | 48 | UPMC-Food101 (Gianmarco) | `results/text_strength/runs.jsonl` | trích embedding 30–60 phút + khoảng 1 giờ |

## Cách A · Chạy trên Kaggle (khuyên dùng, không cần GPU riêng)

1. Đăng nhập Kaggle, xác minh số điện thoại (bắt buộc để bật GPU và Internet).
2. Mở link sau, thay `<notebook>` bằng tên notebook của đợt cần chạy; Kaggle tạo một notebook mới từ GitHub:
   `https://www.kaggle.com/kernels/welcome?src=https://github.com/azktran/mmfl-missing-modality/blob/main/notebooks/<notebook>.ipynb`
3. Cột phải: **Add Input** → gắn dataset của đợt đó (bảng trên).
4. **Settings → Accelerator → GPU T4 x2**; **Settings → Internet → On**.
5. **Save Version → Save & Run All (Commit)**. Có thể tắt trình duyệt; Kaggle tự chạy (tối đa 12 giờ một phiên).
6. Nếu kẹt ở *Queued* quá 30 phút: huỷ phiên rồi Save Version lại (hàng đợi T4 đôi khi kẹt).
7. Xong: tab **Output** → tải file zip (`ket_qua.zip`, `ket_qua_mmimdb.zip`, `ket_qua_text_strength.zip`), giải nén vào gốc repo.

## Cách B · Chạy tay trên máy có GPU (Linux hoặc WSL)

```bash
git clone https://github.com/azktran/mmfl-missing-modality
cd mmfl-missing-modality
python -m venv .venv && source .venv/bin/activate      # Python ≥ 3.10
pip install -r requirements.txt && pip install -e .
pytest -q                                               # phải ra "52 passed"
```

Tải ảnh Food-101 từ Kaggle (dataset UPMC-Food101 của Gianmarco), giải nén sao cho có `images/train/<lớp>/*.jpg` và `images/test/<lớp>/*.jpg`.

### Đợt 1 · Food-101

```bash
python scripts/fetch_upmc_metadata.py --out data/upmc_meta                    # nhãn + chữ: 67.972 train / 22.716 test
python scripts/extract_embeddings.py --images <thư mục images> --meta data/upmc_meta --out feats --batch_size 256
python scripts/prepare_data.py --labels feats/train_y.npy --scenarios configs/exp/*.yaml
python scripts/run_plan.py --feats feats --rq tune --out results/runs.jsonl                     # 8 lần chỉnh trên validation
python scripts/choose_hparams.py results/runs.jsonl                                           # dòng cuối: CHỌN: train.lr=0.003 method.p_drop=0.5
python scripts/run_plan.py --feats feats --skip_rq tune --set train.lr=0.003 method.p_drop=0.5 --out results/runs.jsonl
```

### Đợt 2 · MM-IMDb

Tải dataset `eduardschipatecua/mmimdb` (có `split.json` và thư mục `dataset/`).

```bash
python scripts/prepare_mmimdb.py --root <thư mục mmimdb> --out data/mmimdb_meta
python scripts/extract_embeddings.py --layout mmimdb --images <thư mục mmimdb>/dataset --meta data/mmimdb_meta --out feats_mmimdb
python scripts/prepare_data.py --labels feats_mmimdb/train_y.npy --scenarios configs/exp/K0.yaml configs/exp/K2.yaml configs/exp/N1.yaml configs/exp/N3.yaml \
    --out data/splits_mmimdb --stats results/mmimdb/split_stats.csv
python scripts/run_plan.py --plan results/run_plan_mmimdb.csv --feats feats_mmimdb --splits data/splits_mmimdb --rq tune --out results/mmimdb/runs.jsonl
python scripts/choose_hparams.py results/mmimdb/runs.jsonl                    # CHỌN: train.lr=0.003 method.p_drop=0.3
python scripts/run_plan.py --plan results/run_plan_mmimdb.csv --feats feats_mmimdb --splits data/splits_mmimdb --skip_rq tune \
    --set train.lr=0.003 method.p_drop=0.3 --out results/mmimdb/runs.jsonl
```

### Đợt 3 · Độ mạnh của chữ (dùng lại `feats/` của đợt 1)

```bash
python scripts/prepare_data.py --labels feats/train_y.npy --scenarios configs/exp/K0.yaml configs/exp/N3.yaml --stats /tmp/split_stats.csv
python scripts/run_plan.py --feats feats --plan results/run_plan_textstrength.csv --set train.lr=0.003 method.p_drop=0.5 \
    --out results/text_strength/runs.jsonl
python scripts/analyze_text_strength.py results/text_strength/runs.jsonl --outdir results/text_strength
```

`run_plan.py` bỏ qua lần chạy đã có trong file kết quả: tắt giữa chừng thì chạy lại đúng lệnh đó là chạy tiếp.
Muốn chạy thử nhanh trước: `python scripts/run_experiment.py --feats feats --config configs/exp/K2.yaml --set method.name=adapter seed=0 fl.rounds=3 -v`.

## Sinh lại bảng, hình và bài

```bash
python scripts/make_table.py results/runs.jsonl --outdir results/tables
python scripts/make_figures.py results/runs.jsonl --outdir paper/figures --lang en
python scripts/make_paper_tables.py results/runs.jsonl --outdir paper/tables
python scripts/make_mmimdb_table.py results/mmimdb/runs.jsonl --out paper/tables/mmimdb.tex
cp results/text_strength/text_strength.pdf results/text_strength/txt_share.pdf paper/figures/
cd paper && latexmk main.tex                                                  # XeLaTeX → main.pdf
```

## Kiểm tra kết quả có khớp bài không

| Ở đâu | Số cần thấy |
|---|---|
| `results/tables/summary.md`, N1 Retrain | ảnh-only 68,0 → 33,0 sau T0 |
| N3, ảnh-only cuối | Naive 65,3 · AD-extend 68,1 |
| K2, bảng chính | FedAvg-0 92,2/69,3/82,8 · dropout không adapter 92,4/70,7/84,5 |
| K0, ảnh-only | FedAvg-0 62,9 · AD 67,5 |
| `results/mmimdb/tables/summary.md`, N1 Retrain | ảnh-only 55,0 → 26,3 |
| `results/text_strength/summary.md` | AD-extend − Naive: +2,8 / +1,3 / +0,6 / 0 / 0 |

Cùng loại GPU (T4) cho số trùng khớp tới chữ số cuối (đã chạy lại hai lần). Máy khác (GPU khác, CPU) có thể lệch vài phần mười điểm do phép tính số thực; lệch như vậy vẫn nằm trong độ lệch chuẩn và không đổi kết luận. Lệch lớn hơn 1 điểm thì kiểm tra: đúng `--set train.lr=0.003 method.p_drop=…`, số mẫu train sau `fetch_upmc_metadata` (67.972), và `pytest` có qua hết.

Chạy trên CPU vẫn được nhưng chậm: mỗi lần chạy khoảng 2–3 phút (đợt 1 mất khoảng 5–6 giờ), còn trích embedding trên CPU mất nhiều giờ.
