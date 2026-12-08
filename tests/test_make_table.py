import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("make_table", Path(__file__).parents[1] / "scripts" / "make_table.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def run(method, seed, full, img, scen="K2"):
    return {"scenario": scen, "method": method, "seed": seed, "gap": 5.0, "t0": 0, "rounds": 2,
            "params_trainable": 10, "bytes_total": 2e6,
            "history": [{"round": 1, "full": full / 2, "image_only": 1}, {"round": 2, "full": full, "image_only": 1}],
            "final": {"full": {"acc": full}, "image_only": {"acc": img}, "text_only": {"acc": 50.0}}}


def test_rows_mean_std_and_order():
    runs = [run("adapter", s, 90 + s, 80 + s) for s in range(3)] + [run("fedavg", s, 90.0, 70.0) for s in range(3)]
    rows = mt.rq1_rows(mt.group(runs), "K2")
    assert rows[0][0] == "fedavg"           # theo thứ tự ORDER
    assert rows[1][1] == "91.0 ± 1.0"       # Full của adapter
    assert rows[1][4] == "10.0 ± 0.0"       # Drop của adapter
    c = mt.comm_rows(mt.group(runs))
    assert c[0][2] == "1.00 ± 0.00" and c[0][3] == "2.0 ± 0.0"


def test_main_writes_files(tmp_path, monkeypatch):
    p = tmp_path / "runs.jsonl"
    p.write_text("\n".join(json.dumps(run("fedavg", s, 90.0, 70.0)) for s in range(2)))
    monkeypatch.setattr("sys.argv", ["x", str(p), "--outdir", str(tmp_path / "t")])
    mt.main()
    assert "fedavg" in (tmp_path / "t" / "main.tex").read_text()
