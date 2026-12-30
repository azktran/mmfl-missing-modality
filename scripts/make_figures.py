"""Hình cho bài (I8, I10). Mỗi phương pháp giữ MỘT màu cố định ở mọi hình; có marker + nhãn cuối đường
để không phụ thuộc màu (màu cam/xanh ngọc/vàng có độ tương phản thấp trên nền trắng).

  python scripts/make_figures.py results/runs.jsonl --outdir results/figures
Sinh: missing_rate.pdf, new_modality.pdf, alpha.pdf, comm.pdf (+ .png để xem nhanh).
"""

import argparse
import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOR = {"fedavg": "#257de0", "adapter": "#f47230", "meta_adapter": "#00b894", "pmcmfl": "#f2a600",
         "retrain": "#257de0", "naive": "#6a4ce2", "ad_extend": "#f47230"}
MARK = {"fedavg": "o", "adapter": "s", "meta_adapter": "^", "pmcmfl": "D", "retrain": "o", "naive": "v",
        "ad_extend": "s"}
LABEL = {"fedavg": "FedAvg-0", "adapter": "AD (đề xuất)", "meta_adapter": "Meta-Adapter", "pmcmfl": "PmcmFL-style",
         "retrain": "Retrain", "naive": "Naive", "ad_extend": "AD-mở rộng"}
TEXT, GRID = "#333333", "#e6e6e6"
LABEL_EN = {**LABEL, "adapter": "AD", "ad_extend": "AD-extend"}
EN = {"Accuracy khi chỉ có ảnh": "Image-only accuracy vs. missing rate", "% client thiếu chữ": "% clients missing text",
      "Accuracy ảnh-only (%)": "Image-only {m} (%)", "chữ xuất hiện (T0)": "text arrives ($T_0$)",
      "modality mới xuất hiện giữa chừng": "text added mid-training", "Accuracy đủ modality (%)": "Full-modality {m} (%)",
      "Drop khi thiếu chữ theo độ lệch dữ liệu": "Drop when text is missing, by label skew",
      "Phân phối nhãn giữa client": "Label distribution across clients", "Drop (điểm %)": "Drop (points)",
      "Accuracy theo dung lượng đã truyền (K2, seed 0)": "Accuracy vs. communication (K2, seed 0)",
      "MB đã truyền (lên + xuống)": "MB transferred (up + down)", "Accuracy đủ (%)": "Full-modality {m} (%)"}
LANG = {"lang": "vi", "metric": "accuracy"}


def tr(s):
    if LANG["lang"] != "en":
        return s
    return EN.get(s, s).replace("{m}", LANG["metric"])


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT)


def ms(vals):
    v = np.asarray([x for x in vals if x is not None], float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (np.nan, 0.0)


def end_labels(ax, items, min_gap_frac=0.07):
    """Nhãn ở cuối mỗi đường; đẩy nhãn ra xa nhau nếu sát nhau (tránh chồng chữ)."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda t: t[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, y, m), yl in zip(items, ys):
        ax.annotate((LABEL_EN if LANG["lang"] == "en" else LABEL).get(m, m), (x, y), xytext=(x, yl), textcoords="data", va="center", fontsize=8.5,
                    color=TEXT, xycoords="data")
    ax.set_ylim(lo, max(hi, ys[-1] + gap))


def save(fig, out, name, synth):
    if synth:
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.text(0.99, 0.985, "EMBEDDING GIẢ — không dùng cho bài", ha="right", va="top", fontsize=8, color="#c00")
    else:
        fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--lang", default="vi", choices=["vi", "en"])
    ap.add_argument("--metric", default="accuracy", help="tên chỉ số trên trục (en), vd. micro-F1")
    ap.add_argument("--only", default=None, help="chỉ vẽ các hình này, cách nhau bằng dấu phẩy")
    ap.add_argument("--compact", action="store_true", help="khổ nhỏ, chữ to, không tiêu đề: dùng cho bài báo")
    a = ap.parse_args()
    small = (3.7, 2.5) if a.compact else (5.2, 3.4)
    LANG.update(lang=a.lang, metric=a.metric)
    runs = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
    # bỏ các lần chỉnh siêu tham số (chấm trên validation, cấu hình khác) — giống make_table.py
    runs = [r for r in runs if not (r.get("eval_on") == "val" or r.get("plan_overrides"))]
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["scenario"], r["method"])].append(r)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    synth = any(r.get("synthetic") for r in runs)
    made = []

    # 1) RQ1: accuracy khi thiếu chữ theo tỉ lệ client thiếu
    rates = {"K0": 0, "K1": 30, "K2": 50, "K3": 70}
    fig, ax = plt.subplots(figsize=small)
    labels = []
    for m in ("fedavg", "adapter", "meta_adapter"):
        pts = [(rates[k], *ms([r["final"]["image_only"]["acc"] for r in g[(k, m)]])) for k in rates if g[(k, m)]]
        if len(pts) < 2:
            continue
        x, y, e = map(np.array, zip(*pts))
        ax.errorbar(x, y, yerr=e, color=COLOR[m], marker=MARK[m], lw=2, ms=6, capsize=3)
        labels.append((x[-1] + 3, y[-1], m))
    end_labels(ax, labels)
    style(ax, tr("Accuracy khi chỉ có ảnh"), tr("% client thiếu chữ"), tr("Accuracy ảnh-only (%)"))
    ax.set_xticks(list(rates.values()))
    ax.set_xlim(-5, 98 if a.compact else 90)
    if a.compact:
        ax.set_title("", loc="left")
    save(fig, out, "missing_rate", synth)
    made.append("missing_rate")

    # 2) RQ6: accuracy theo round quanh T0
    for scen in ("N1", "N2", "N3"):
        ms_ = [m for m in ("retrain", "naive", "ad_extend", "meta_adapter") if g[(scen, m)]]
        if not ms_:
            continue
        fig, ax = plt.subplots(figsize=((6.6, 1.95) if scen == "N1" else small) if a.compact else (5.6, 3.4))
        t0 = g[(scen, ms_[0])][0]["t0"]
        labels = []
        for m in ms_:
            H = [{h["round"]: h["full"] for h in r["history"]} for r in g[(scen, m)]]
            rounds = sorted(H[0])
            y = np.array([np.mean([h[k] for h in H]) for k in rounds])
            ax.plot(rounds, y, color=COLOR[m], marker=MARK[m], markevery=max(1, len(rounds) // 8), lw=2, ms=5,
                    label=(LABEL_EN if LANG["lang"] == "en" else LABEL).get(m, m))
            labels.append((rounds[-1] + 0.02 * max(rounds), y[-1], m))
        if a.compact:
            ax.set_ylim(0, 105 if a.metric == "accuracy" else 80)
            ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        else:
            end_labels(ax, labels)
        ax.axvline(t0, color="#999999", ls="--", lw=1)
        ax.annotate(tr("chữ xuất hiện (T0)"), (t0, ax.get_ylim()[1]), xytext=(-4 if a.compact else 4, -12), textcoords="offset points",
                    ha="right" if a.compact else "left", fontsize=8.5, color=TEXT)
        style(ax, f"{scen}: " + tr("modality mới xuất hiện giữa chừng"), "Round", tr("Accuracy đủ modality (%)"))
        if not a.compact:
            ax.set_xlim(right=max(rounds) * 1.22)
        else:
            ax.set_ylabel(ax.get_ylabel().replace("Full-modality", "Full"))
            ax.set_title("", loc="left")
        name = "new_modality" if scen == "N1" else f"new_modality_{scen}"
        save(fig, out, name, synth)
        made.append(name)

    # 3) RQ4: Drop theo độ lệch dữ liệu
    alphas = [("K6", "α=0.1"), ("K2", "α=0.5"), ("K7", "α=1.0"), ("K8", "IID")]
    fig, ax = plt.subplots(figsize=small)
    w = 0.38
    for i, m in enumerate(("fedavg", "adapter")):
        vals = [ms([r["final"]["full"]["acc"] - r["final"]["image_only"]["acc"] for r in g[(k, m)]]) for k, _ in alphas]
        x = np.arange(len(alphas)) + (i - 0.5) * w
        ax.bar(x, [v[0] for v in vals], w * 0.92, yerr=[v[1] for v in vals], color=COLOR[m], label=(LABEL_EN if LANG["lang"] == "en" else LABEL)[m],
               capsize=3, hatch=None if i == 0 else "//", edgecolor="white", linewidth=0)
    ax.set_xticks(np.arange(len(alphas)), [l for _, l in alphas])
    style(ax, tr("Drop khi thiếu chữ theo độ lệch dữ liệu"), tr("Phân phối nhãn giữa client"), tr("Drop (điểm %)"))
    ax.legend(frameon=False, fontsize=8.5, **(dict(ncol=2, loc="lower right", bbox_to_anchor=(1, 1)) if a.compact else {}))
    if a.compact:
        ax.set_title("", loc="left")
    save(fig, out, "alpha", synth)
    made.append("alpha")

    # 4) RQ2: accuracy theo MB đã truyền (K2)
    fig, ax = plt.subplots(figsize=small)
    labels = []
    for m in ("fedavg", "adapter", "meta_adapter", "pmcmfl"):
        if not g[("K2", m)]:
            continue
        r = g[("K2", m)][0]
        x = [h["bytes_cum"] / 1e6 for h in r["history"]]
        y = [h["full"] for h in r["history"]]
        ax.plot(x, y, color=COLOR[m], marker=MARK[m], markevery=max(1, len(x) // 8), lw=2, ms=5)
        labels.append((x[-1] * 1.02, y[-1], m))
    end_labels(ax, labels)
    style(ax, tr("Accuracy theo dung lượng đã truyền (K2, seed 0)"), tr("MB đã truyền (lên + xuống)"), tr("Accuracy đủ (%)"))
    ax.set_xlim(right=ax.get_xlim()[1] * 1.25)
    save(fig, out, "comm", synth)
    made.append("comm")
    print("Đã vẽ:", ", ".join(made), "→", out)


if __name__ == "__main__":
    main()
