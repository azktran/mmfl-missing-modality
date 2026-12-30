# paper/ — bản thảo LaTeX

Tên bài: **Adding a Modality Mid-Training in Federated Learning: Who Gets Left Behind?** (đổi 19/12/2026; tên cũ: Growing Modalities in Federated Learning: An Empirical Study on UPMC Food-101).

| Thư mục / file | Nội dung | Ai sửa |
|---|---|---|
| `sections/*.tex` | từng mục, đã viết đầy đủ bằng tiếng Anh (08/12) | người được phân công rà lại |
| `tables/*.tex` | **sinh tự động** — không sửa tay | `python scripts/make_paper_tables.py results/runs.jsonl --outdir paper/tables` |
| `figures/*.pdf` | chép từ `results/figures/` (+ `architecture.pdf` từ `scripts/make_arch_figure.py`) | chạy lại script rồi chép |
| `refs.bib` | trích dẫn đã kiểm (ghi chú ở `docs/related_work.md`) | thêm khi cần |

Định dạng: mẫu **ICLR 2027** (nộp qua OpenReview), phần chính 9 trang.

| File chính | Dùng cho |
|---|---|
| `main.tex` → `main.pdf` | bản có tên tác giả: nộp môn học, arXiv |
| `main_anonymous.tex` → `main_anonymous.pdf` | bản ẩn danh: OpenReview |
| `body.tex` | nội dung chung của hai bản, gọi các mục trong `sections/` |

Biên dịch: `cd paper && latexmk main.tex main_anonymous.tex` (pdfLaTeX; tên tiếng Việt cần gói `vntex`, Overleaf có sẵn).
Overleaf: New Project → Upload Project → tải file zip của thư mục này, Compiler để **pdfLaTeX**.
