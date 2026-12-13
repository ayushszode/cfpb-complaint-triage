"""02_label.py must keep dates as readable YYYY-MM-DD text (not raw numbers)."""
import gzip, os, subprocess, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_label_step_keeps_iso_dates(tmp_path):
    src = tmp_path / "s.csv.gz"
    pd.DataFrame({
        "date_received": ["2023-01-05", "2023-02-10"], "product": ["Credit card", "Credit card"],
        "sub_product": ["", ""], "issue": ["Fraud or scam", "Fees or interest"], "sub_issue": ["", ""],
        "narrative": ["x" * 60, "y" * 60], "complaint_id": ["1", "2"],
    }).to_csv(src, index=False, compression="gzip")
    out = tmp_path / "l.csv.gz"
    subprocess.run([sys.executable, os.path.join(ROOT, "02_label.py"), "--input", str(src), "--out", str(out)],
                   check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True)
    got = pd.read_csv(out, dtype=str)
    assert list(got["date_received"]) == ["2023-01-05", "2023-02-10"]
    assert list(got["risk_group"]) == ["high", "medium"]
