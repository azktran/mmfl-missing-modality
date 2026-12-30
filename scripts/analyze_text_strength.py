"""Phân tích thí nghiệm S1 (độ mạnh của chữ, Food-101, N3).

  python scripts/analyze_text_strength.py results/text_strength/runs.jsonl --outdir results/text_strength
Sinh: summary.md, summary.csv, text_strength.pdf/.png (nhãn tiếng Anh, dùng cho bài).
Mỗi số: trung bình ± độ lệch chuẩn (ddof=1) qua 3 seed.
"""

import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--outdir", default="results/text_strength")
    ap.add_argument("--extra", nargs=4, action="append", default=[], metavar=("X", "Y", "ERR", "LABEL"),
                    help="thêm một điểm đo từ thí nghiệm khác, vd chữ đã xoá tên món: --extra -39.3 0.59 0.22 'names removed'")
    ap.add_argument("--compact", action="store_true", help="khổ nhỏ, chữ to, không tiêu đề: dùng cho bài báo")
    a = ap.parse_args()
    small = (3.7, 2.5) if a.compact else (5.2, 3.4)
    runs = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
    if any(r.get("synthetic") for r in runs):
        print("CẢNH BÁO: có kết quả embedding GIẢ")
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["method"], float(r.get("text_corrupt", 0)))].append(r)
    img_fl = ms([r["final"]["image_only"]["acc"] for r in g[("uni_image", 0.0)]])
    levels = sorted({s for (m, s) in g if m == "naive"})
    rows = []
    for s in levels:
        txt = ms([r["final"]["text_only"]["acc"] for r in g[("uni_text", s)]])
        row = {"s": s, "text_only_fl": txt, "image_only_fl": img_fl, "advantage": txt[0] - img_fl[0]}
        per_seed = {}
        for m in ("naive", "ad_extend"):
            rs = sorted(g[(m, s)], key=lambda r: r["seed"])
            row[f"{m}_full"] = ms([r["final"]["full"]["acc"] for r in rs])
            row[f"{m}_img"] = ms([r["final"]["image_only"]["acc"] for r in rs])
            t0 = rs[0]["t0"]
            pre = [{h["round"]: h["image_only"] for h in r["history"]}[t0 - 1] for r in rs]
            row[f"{m}_img_pre"] = ms(pre)
            per_seed[m] = {r["seed"]: r["final"]["image_only"]["acc"] for r in rs}
            row[f"{m}_txt_share"] = ms([r["history"][-1].get("txt_share", np.nan) for r in rs])
            row[f"{m}_upd_cos"] = ms([np.nanmean([h.get("upd_cos", np.nan) for h in r["history"] if h["round"] >= t0])
                                      for r in rs])
        # chênh theo từng seed (cùng cách chia client) → độ lệch chuẩn của hiệu
        diffs = [per_seed["ad_extend"][k] - per_seed["naive"][k] for k in per_seed["naive"] if k in per_seed["ad_extend"]]
        row["gain"] = ms(diffs)
        row["naive_forget"] = (row["naive_img_pre"][0] - row["naive_img"][0], 0.0)
        rows.append(row)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"  # noqa: E731
    md = ["# S1 · Độ mạnh của chữ (Food-101, N3, 3 seed)", "",
          f"Image-only FL (không đổi theo s): {f(img_fl)}", "",
          "| s (tỉ lệ chữ bị thay) | Text-only FL | Chữ − ảnh | Naive ảnh-only cuối | AD-mở rộng ảnh-only cuối | "
          "AD-mở rộng − Naive (theo seed) | Naive tụt so với T0−1 | Naive full | AD-mở rộng full |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['s']:g} | {f(r['text_only_fl'])} | {r['advantage']:+.1f} | {f(r['naive_img'])} | "
                  f"{f(r['ad_extend_img'])} | {r['gain'][0]:+.1f} ± {r['gain'][1]:.1f} | {r['naive_forget'][0]:+.1f} | "
                  f"{f(r['naive_full'])} | {f(r['ad_extend_full'])} |")
    md += ["", "## Chẩn đoán cơ chế (cuối huấn luyện; cosine = trung bình các round sau T0)", "",
           "| s | Naive txt_share | AD-mở rộng txt_share | Naive cos(cập nhật có chữ, chỉ ảnh) | AD-mở rộng cos |",
           "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['s']:g} | {r['naive_txt_share'][0]:.3f} ± {r['naive_txt_share'][1]:.3f} | "
                  f"{r['ad_extend_txt_share'][0]:.3f} ± {r['ad_extend_txt_share'][1]:.3f} | "
                  f"{r['naive_upd_cos'][0]:+.2f} ± {r['naive_upd_cos'][1]:.2f} | "
                  f"{r['ad_extend_upd_cos'][0]:+.2f} ± {r['ad_extend_upd_cos'][1]:.2f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["s", "text_only_fl", "advantage", "naive_img", "ad_extend_img", "gain_mean", "gain_sd",
                    "naive_forget", "naive_full", "ad_extend_full"])
        for r in rows:
            w.writerow([r["s"], round(r["text_only_fl"][0], 2), round(r["advantage"], 2), round(r["naive_img"][0], 2),
                        round(r["ad_extend_img"][0], 2), round(r["gain"][0], 2), round(r["gain"][1], 2),
                        round(r["naive_forget"][0], 2), round(r["naive_full"][0], 2), round(r["ad_extend_full"][0], 2)])
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=small)
    x = np.array([r["advantage"] for r in rows])
    y = np.array([r["gain"][0] for r in rows])
    e = np.array([r["gain"][1] for r in rows])
    ax.axhline(0, color="#999999", lw=1)
    ax.errorbar(x, y, yerr=e, color="#f47230", marker="s", lw=2, ms=6, capsize=3)
    for r, xi, yi in zip(rows, x, y):
        ax.annotate(f"s={r['s']:g}", (xi, yi), xytext=(5, -11) if yi > 0.3 else (-6, 8),
                    textcoords="offset points", fontsize=8, color="#333333")
    for ex in a.extra:
        xe, ye, ee = map(float, ex[:3])
        ax.errorbar([xe], [ye], yerr=[ee], color="#1f6f8b", marker="D", ms=7, capsize=3, lw=0, elinewidth=1.5)
        ax.annotate(ex[3], (xe, ye), xytext=(-48, 16), textcoords="offset points", fontsize=8, color="#1f6f8b")
    if a.compact:
        ax.set_xlim(right=max(x) + 14)
    else:
        ax.set_title("Benefit of AD-extend over Naive at N3", color="#333333", fontsize=11, loc="left")
    ax.set_xlabel("Text-only FL − Image-only FL (points)" if a.compact
                  else "Text advantage: Text-only FL − Image-only FL (points)", color="#333333")
    ax.set_ylabel("AD-extend − Naive (points)" if a.compact else "Image-only acc., AD-extend − Naive", color="#333333")
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "text_strength.pdf")
    fig.savefig(out / "text_strength.png", dpi=150)
    plt.close(fig)

    # Hình cơ chế: txt_share theo round, s nhỏ nhất và lớn nhất (mức chữ mạnh / yếu)
    fig, ax = plt.subplots(figsize=small)
    for s_, ls in ((levels[0], "-"), (levels[-1], "--")):
        for m, col in (("naive", "#6a4ce2"), ("ad_extend", "#f47230")):
            H = [{h["round"]: h.get("txt_share") for h in r["history"]} for r in g[(m, s_)]]
            if not H:
                continue
            rounds = sorted(H[0])
            y = [np.mean([h[k] for h in H if h.get(k) is not None]) for k in rounds]
            ax.plot(rounds, y, color=col, ls=ls, lw=2,
                    label=f"{'Naive' if m == 'naive' else 'AD-extend'}, s={s_:g}")
    ax.set_title("Fusion weight on text (N3)", color="#333333", fontsize=11, loc="left")
    ax.set_xlabel("Round", color="#333333")
    ax.set_ylabel("Text share of fusion weights", color="#333333")
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "txt_share.pdf")
    fig.savefig(out / "txt_share.png", dpi=150)


if __name__ == "__main__":
    main()
