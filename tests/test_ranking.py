import numpy as np
from triage.modeling import ranking_report, recall_at_flag_rate


def _toy():
    # 10 complaints, 2 truly high. Scores rank them 1st and 4th.
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    return y, p


def test_review_queue_numbers():
    y, p = _toy()
    r = ranking_report(y, p, review_shares=(0.1, 0.4), recalls=(0.5, 1.0))
    assert r["base_rate"] == 0.2
    top10 = r["review_queue"]["top_10pct"]
    assert top10["complaints_read"] == 1 and top10["precision"] == 1.0 and top10["lift_vs_random"] == 5.0
    top40 = r["review_queue"]["top_40pct"]
    assert top40["complaints_read"] == 4 and top40["precision"] == 0.5 and top40["recall"] == 1.0
    assert r["flag_rate_for_recall"]["recall_50"] == 0.1   # 1 of 10 flagged catches 1 of 2
    assert r["flag_rate_for_recall"]["recall_100"] == 0.4  # need 4 of 10 to catch both


def test_recall_at_flag_rate():
    y, p = _toy()
    assert recall_at_flag_rate(y, p, 0.1) == 0.5
    assert recall_at_flag_rate(y, p, 0.4) == 1.0


def test_queue_cutoffs_pick_top_shares():
    from triage.modeling import queue_cutoffs
    p = np.arange(1, 101) / 100.0           # scores 0.01 ... 1.00
    cuts = queue_cutoffs(p, shares=(0.05, 0.10))
    assert (p >= cuts["top_5pct"]).sum() in (5, 6)
    assert (p >= cuts["top_10pct"]).sum() in (10, 11)
    assert cuts["top_5pct"] > cuts["top_10pct"]
