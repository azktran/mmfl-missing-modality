import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("make_table", Path(__file__).parents[1] / "scripts" / "make_table.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def test_rows_mean_std_and_order():
    def run(method, seed, full, img):
        return {"scenario": "K2", "method": method, "seed": seed,
                "final": {"full": {"acc": full}, "image_only": {"acc": img}, "text_only": {"acc": 50.0}}}
    runs = [run("adapter", s, 90 + s, 80 + s) for s in range(3)] + [run("fedavg", s, 90.0, 70.0) for s in range(3)]
    rows = mt.build_rows(runs, "K2", "acc")
    assert rows[0].startswith("fedavg")          # theo thứ tự ORDER
    assert "91.0 $\\pm$ 1.0" in rows[1]          # Full của adapter
    assert "10.0 $\\pm$ 0.0" in rows[1]          # Drop của adapter
