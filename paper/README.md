# paper/ — bản thảo LaTeX

Tên bài: **Adding a Modality Mid-Training in Federated Learning: Who Gets Left Behind?** (đổi 19/12/2026; tên cũ: Growing Modalities in Federated Learning: An Empirical Study on UPMC Food-101).

| Thư mục / file | Nội dung | Ai sửa |
|---|---|---|
| `main.tex` | khung bài, gọi các mục | ít khi sửa |
| `sections/*.tex` | từng mục, đã viết đầy đủ bằng tiếng Anh (08/12); chỉ còn `\todo` ở tên tác giả trong `main.tex` | người được phân công rà lại |
| `tables/*.tex` | **sinh tự động** — không sửa tay | `python scripts/make_paper_tables.py results/runs.jsonl --outdir paper/tables` |
| `figures/*.pdf` | chép từ `results/figures/` (+ `architecture.pdf` từ `scripts/make_arch_figure.py`) | chạy lại script rồi chép |
| `refs.bib` | trích dẫn đã kiểm (ghi chú ở `docs/related_work.md`) | thêm khi cần |

Biên dịch: `cd paper && latexmk main.tex` (XeLaTeX).
Overleaf: tải cả thư mục `paper/` lên, Menu → Compiler → **XeLaTeX**. Khi đã xoá hết `\todo`, pdfLaTeX cũng chạy được.
Khung hiện tại khoảng 8 trang tính cả hình, bảng và phụ lục.
