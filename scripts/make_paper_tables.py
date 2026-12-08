"""Bảng LaTeX (tiếng Anh) cho bài báo, sinh từ results/runs.jsonl.

  python scripts/make_paper_tables.py results/runs.jsonl --outdir paper/tables
Sinh: scenarios.tex (Bảng 1), new_modality.tex (Bảng 2), natural_dropout.tex (Bảng 3),
      main_k2.tex (Bảng 4), appendix_k5_k8.tex. Mỗi ô: trung bình ± độ lệch chuẩn (ddof=1) qua seed.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from mmfl.eval.metrics import rounds_to_threshold

NAME = {"fedavg": "FedAvg-0", "fedprox": "FedProx", "local": "Local", "centralized": "Centralized",
        "uni_image": "Image-only FL", "uni_text": "Text-only FL", "pmcmfl": "PmcmFL-style",
        "adapter": "AD (adapter + dropout)", "adapter_nodrop": "\\quad w/o dropout",
        "adapter_noadapter": "\\quad w/o adapter (dropout only)", "meta_adapter": "Meta-Adapter",
        "retrain": "Retrain", "naive": "Naive", "ad_extend": "AD-extend"}


def ms(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def cell(v, bold=False, d=1):
    m, s = ms(v)
    if np.isnan(m):
        return "--"
    t = f"{m:.{d}f}\\,$\\pm$\\,{s:.{d}f}"
    return f"\\textbf{{{m:.{d}f}}}\\,$\\pm$\\,{s:.{d}f}" if bold else t


def table(caption, label, colspec, header, body, note=None):
    out = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule", *body, "\\bottomrule",
           "\\end{tabular}"]
    if note:
        out.append(f"\\\\[2pt]\\footnotesize {note}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def best(g, scen, methods, key):
    vals = {m: ms(key(g[(scen, m)]))[0] for m in methods if g[(scen, m)]}
    return max(vals, key=vals.get) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--outdir", default="paper/tables")
    a = ap.parse_args()
    runs = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
    runs = [r for r in runs if not (r.get("eval_on") == "val" or r.get("plan_overrides"))]
    if any(r.get("synthetic") for r in runs):
        raise SystemExit("runs.jsonl chứa kết quả embedding GIẢ — không sinh bảng cho bài")
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["scenario"], r["method"])].append(r)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    F = lambda rs, sc="full": [r["final"][sc]["acc"] for r in rs]  # noqa: E731

    # Bảng 1: kịch bản
    sc_rows = [
        ("K0", "--", "0\\%", "$\\alpha{=}0.5$"), ("K1", "text", "30\\%", "$\\alpha{=}0.5$"),
        ("K2$^\\ast$", "text", "50\\%", "$\\alpha{=}0.5$"), ("K3", "text", "70\\%", "$\\alpha{=}0.5$"),
        ("K4", "image", "50\\%", "$\\alpha{=}0.5$"), ("K5", "mixed", "50\\%", "$\\alpha{=}0.5$"),
        ("K6", "text", "50\\%", "$\\alpha{=}0.1$"), ("K7", "text", "50\\%", "$\\alpha{=}1.0$"),
        ("K8", "text", "50\\%", "IID"),
        ("N1$^\\ast$", "text arrives at $T_0{=}25$", "50\\% gain it", "$\\alpha{=}0.5$"),
        ("N2", "text arrives at $T_0{=}25$", "20\\% gain it", "$\\alpha{=}0.5$"),
        ("N3", "text arrives at $T_0{=}25$", "80\\% gain it", "$\\alpha{=}0.5$")]
    (out / "scenarios.tex").write_text(table(
        "Scenarios. K: client-level missing modality (fixed for the whole run). N: all clients start image-only and a "
        "fraction of them gains text at round $T_0$. $^\\ast$ main scenarios. 10 clients, 50 rounds, 3 seeds.",
        "tab:scenarios", "llll", "ID & Missing / new modality & Clients affected & Label split",
        [" & ".join(r) + " \\\\" for r in sc_rows]), encoding="utf-8")

    # Bảng 2: modality mới
    body = []
    for scen in ("N1", "N2", "N3"):
        meths = [m for m in ("retrain", "naive", "meta_adapter", "ad_extend") if g[(scen, m)]]
        bf = best(g, scen, meths, F)
        bi = best(g, scen, meths, lambda rs: F(rs, "image_only"))
        for i, m in enumerate(meths):
            rs = g[(scen, m)]
            t0 = rs[0]["t0"]
            at = lambda r, k: {h["round"]: h["image_only"] for h in r["history"]}.get(k)  # noqa: E731
            rec = [rounds_to_threshold([(h["round"], h["full"]) for h in r["history"] if h["round"] >= t0], 0.95)
                   for r in rs]
            body.append(" & ".join([
                f"\\multirow{{{len(meths)}}}{{*}}{{{scen}}}" if i == 0 else "", NAME[m],
                cell([at(r, t0 - 1) for r in rs]), cell([at(r, t0 + 1) for r in rs]),
                cell(F(rs), m == bf), cell(F(rs, "image_only"), m == bi),
                cell([x - t0 for x in rec if x], d=1)]) + " \\\\")
        body.append("\\midrule")
    body = body[:-1]
    (out / "new_modality.tex").write_text(table(
        "Adding text mid-training (RQ6). Image-only accuracy (\\%) just before and after $T_0$ measures harm to the "
        "existing model; final accuracies after 50 rounds; recovery = rounds after $T_0$ to reach 95\\% of the final "
        "full-modality accuracy. Best final value per scenario in bold.",
        "tab:newmod", "llccccc",
        "& Method & Img.\\ @$T_0{-}1$ & Img.\\ @$T_0{+}1$ & Full (final) & Img.\\ (final) & Recovery",
        body), encoding="utf-8")

    # Bảng 3: dropout tự nhiên
    body = []
    for scen, lab, miss in (("K0", "0\\% miss text", "image_only"), ("K1", "30\\% miss text", "image_only"),
                            ("K2", "50\\% miss text", "image_only"), ("K3", "70\\% miss text", "image_only"),
                            ("K4", "50\\% miss image", "text_only")):
        a0, a1 = g[(scen, "fedavg")], g[(scen, "adapter")]
        if not a0 or not a1:
            continue
        d = ms(F(a1, miss))[0] - ms(F(a0, miss))[0]
        body.append(" & ".join([lab, cell(F(a0)), cell(F(a1)), cell(F(a0, "image_only")), cell(F(a1, "image_only")),
                                cell(F(a0, "text_only")), cell(F(a1, "text_only")), f"{d:+.1f}"]) + " \\\\")
    (out / "natural_dropout.tex").write_text(table(
        "Missing clients act as natural modality dropout. FedAvg-0 vs.\\ AD (adapter + modality dropout, $p{=}0.5$). "
        "$\\Delta$ = AD $-$ FedAvg-0 on the modality the missing clients still have.",
        "tab:natural", "lccccccc",
        "Scenario & \\multicolumn{2}{c}{Full} & \\multicolumn{2}{c}{Image only} & \\multicolumn{2}{c}{Text only} & $\\Delta$ \\\\\n"
        " & FedAvg-0 & AD & FedAvg-0 & AD & FedAvg-0 & AD &", body), encoding="utf-8")

    # Bảng 4: K2 đầy đủ
    order = ["centralized", "local", "uni_image", "uni_text", "fedavg", "fedprox", "pmcmfl",
             "adapter", "adapter_nodrop", "adapter_noadapter", "meta_adapter"]
    meths = [m for m in order if g[("K2", m)]]
    fed = [m for m in meths if m not in ("centralized", "local", "uni_image", "uni_text")]
    bests = {sc: best(g, "K2", fed, lambda rs, sc=sc: F(rs, sc)) for sc in ("full", "image_only", "text_only")}
    body = []
    for m in meths:
        rs = g[("K2", m)]
        if m == "fedavg":
            body.append("\\midrule")
        body.append(" & ".join([NAME[m]] + [cell(F(rs, sc), bests[sc] == m) for sc in ("full", "image_only", "text_only")]
                               + [cell([r["gap"] for r in rs])]) + " \\\\")
    (out / "main_k2.tex").write_text(table(
        "Main scenario K2 (50\\% of clients miss text, $\\alpha{=}0.5$). Accuracy (\\%) on the full test set under three "
        "test conditions; Gap = mean accuracy of complete clients minus clients missing text (lower is fairer). "
        "Best federated value in bold.",
        "tab:k2", "lcccc", "Method & Full & Image only & Text only & Gap $\\downarrow$", body), encoding="utf-8")

    # Phụ lục: K5–K8
    body = []
    for scen in ("K5", "K6", "K7", "K8"):
        for m in ("fedavg", "pmcmfl", "adapter"):
            rs = g[(scen, m)]
            if rs:
                body.append(" & ".join([scen, NAME[m]] + [cell(F(rs, sc)) for sc in ("full", "image_only", "text_only")]
                                       + [cell([r["gap"] for r in rs])]) + " \\\\")
    (out / "appendix_k5_k8.tex").write_text(table(
        "Mixed missing modality (K5) and label skew (K6: $\\alpha{=}0.1$, K7: $\\alpha{=}1.0$, K8: IID).",
        "tab:app", "llcccc", "Scen. & Method & Full & Image only & Text only & Gap", body), encoding="utf-8")
    print("→", ", ".join(sorted(p.name for p in out.glob("*.tex"))))


if __name__ == "__main__":
    main()
