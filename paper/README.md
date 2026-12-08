# paper/ — bản thảo LaTeX

Tên bài: **Growing Modalities in Federated Learning: An Empirical Study on UPMC Food-101** (chốt 08/12/2026).

| Thư mục / file | Nội dung | Ai sửa |
|---|---|---|
| `main.tex` | khung bài, gọi các mục | ít khi sửa |
| `sections/*.tex` | từng mục; chỗ cần viết đánh dấu `\todo{…}` (đỏ trong PDF), kèm số liệu đã kiểm | người được phân công |
| `tables/*.tex` | **sinh tự động** — không sửa tay | `python scripts/make_paper_tables.py results/runs.jsonl --outdir paper/tables` |
| `figures/*.pdf` | chép từ `results/figures/` (+ `architecture.pdf` từ `scripts/make_arch_figure.py`) | chạy lại script rồi chép |
| `refs.bib` | trích dẫn đã kiểm (ghi chú ở `docs/related_work.md`) | thêm khi cần |

Biên dịch: `cd paper && latexmk main.tex` (XeLaTeX, vì ghi chú `\todo` bằng tiếng Việt).
Overleaf: tải cả thư mục `paper/` lên, Menu → Compiler → **XeLaTeX**. Khi đã xoá hết `\todo`, pdfLaTeX cũng chạy được.
Khung hiện tại khoảng 8 trang tính cả hình, bảng và phụ lục.
