"""So kết quả CHẠY LẠI với kết quả đã công bố, từng lần chạy một (dùng khi kiểm chứng).

  python scripts/compare_runs.py results/runs.jsonl <file chạy lại>/runs.jsonl
Ghép theo (kịch bản, phương pháp, seed, overrides, text_corrupt); in độ lệch lớn nhất của điểm cuối
(full / chỉ ảnh / chỉ chữ, đơn vị điểm %) và kết luận:
  TRÙNG KHỚP        lệch ≤ 0,05   (cùng GPU T4 trên Kaggle phải ra như vậy)
  TRONG SAI SỐ      lệch ≤ 1,0    (GPU/CPU khác: chấp nhận được, không đổi kết luận)
  CẦN XEM LẠI       lệch > 1,0
"""
import argparse
import json


def key(r):
    return (r["scenario"], r["method"], r["seed"], json.dumps(r.get("plan_overrides") or {}, sort_keys=True),
            float(r.get("text_corrupt", 0) or 0), r.get("eval_on", "test"))


def load(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[key(r)] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("published")
    ap.add_argument("rerun")
    a = ap.parse_args()
    pub, new = load(a.published), load(a.rerun)
    common = sorted(set(pub) & set(new))
    if not common:
        raise SystemExit("Không có lần chạy nào trùng khoá — kiểm tra lại hai file")
    worst = 0.0
    rows = []
    for k in common:
        d = max(abs(pub[k]["final"][c]["acc"] - new[k]["final"][c]["acc"]) for c in ("full", "image_only", "text_only")
                if c in pub[k]["final"] and c in new[k]["final"])
        worst = max(worst, d)
        rows.append((d, k))
    rows.sort(reverse=True)
    print(f"So {len(common)} lần chạy chung (công bố: {len(pub)}, chạy lại: {len(new)})")
    print("Lệch lớn nhất 5 lần chạy:")
    for d, k in rows[:5]:
        print(f"  {d:6.2f} điểm  {k[0]:>3} {k[1]:<20} seed {k[2]}  s={k[4]:g}")
    verdict = "TRÙNG KHỚP" if worst <= 0.05 else "TRONG SAI SỐ" if worst <= 1.0 else "CẦN XEM LẠI"
    print(f"KẾT LUẬN: {verdict} (lệch lớn nhất {worst:.2f} điểm)")


if __name__ == "__main__":
    main()
