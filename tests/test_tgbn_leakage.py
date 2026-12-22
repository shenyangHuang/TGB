import csv
import importlib.util
from pathlib import Path
import numpy as np

from tgb.nodeproppred.dataset import (
    LabelReleaseQueue,
    NodePropPredDataset,
    normalize_token_edge_feat,
)


def _make_stub_dataset(label_dict):
    """Create a minimal NodePropPredDataset instance without touching disk."""
    ds = NodePropPredDataset.__new__(NodePropPredDataset)
    ds.name = "tgbn-trade"
    ds.label_dict = label_dict
    ds.label_ts = np.sort(np.array(list(label_dict.keys()), dtype=np.int64))
    ds.label_ts_idx = 0
    return ds


def test_iter_label_steps_no_future_edges():
    """No processed edge may have t >= label_ts at prediction time."""
    label_dict = {
        10: {1: np.array([1.0, 0.0])},
        20: {1: np.array([0.0, 1.0])},
        30: {2: np.array([0.5, 0.5])},
    }
    ds = _make_stub_dataset(label_dict)

    # Single batch spanning all three label timestamps
    batch_t = np.array([5, 9, 10, 15, 20, 25, 30, 35], dtype=np.int64)
    processed_ts = []
    seen_label_ts = []

    for pre_mask, label_tuple in ds.iter_label_steps(batch_t):
        processed_ts.extend(batch_t[pre_mask].tolist())
        if label_tuple is not None:
            cur_label_t = int(label_tuple[0][0])
            seen_label_ts.append(cur_label_t)
            assert all(t < cur_label_t for t in processed_ts), (
                f"Leaked edge with t >= {cur_label_t}: {processed_ts}"
            )

    assert seen_label_ts == [10, 20, 30]
    assert processed_ts == batch_t.tolist()


def test_flush_remaining_labels_scores_final_ts():
    """The final label timestamp is scored even if it is after the last edge batch."""
    label_dict = {
        10: {1: np.array([1.0, 0.0])},
        25: {1: np.array([0.0, 1.0])},
    }
    ds = _make_stub_dataset(label_dict)

    batch_t = np.array([5, 10, 15], dtype=np.int64)
    scored = []
    for _, label_tuple in ds.iter_label_steps(batch_t):
        if label_tuple is not None:
            scored.append(int(label_tuple[0][0]))

    for label_tuple in ds.flush_remaining_labels():
        scored.append(int(label_tuple[0][0]))

    assert scored == [10, 25]


def test_label_release_queue_respects_window():
    """Labels at ts must not be released before cur_t >= ts + label_window."""
    window = 7 * 86400
    q = LabelReleaseQueue(label_window=window)
    q.enqueue(0, np.array([1]), np.array([[1.0, 0.0]]))
    q.enqueue(86400, np.array([1]), np.array([[0.0, 1.0]]))

    # Still inside the first label's 7-day window
    assert q.release_ready(6 * 86400) == []

    # First window closes at t = 7 * 86400; second is still open
    ready = q.release_ready(7 * 86400)
    assert len(ready) == 1
    assert ready[0][0] == 0

    # Second window closes at t = 8 * 86400
    ready2 = q.release_ready(8 * 86400)
    assert len(ready2) == 1
    assert ready2[0][0] == 86400


def test_normalize_token_edge_feat_guards_nonpositive():
    """Token log transform must guard w <= 0 and produce finite values."""
    raw = np.array([[0.0, 1.0], [-5.0, 0.0], [1.0, 1.0], [10.0, 0.0]], dtype=np.float64)
    norm = normalize_token_edge_feat(raw)
    assert np.all(np.isfinite(norm))
    assert np.isclose(norm[2, 0], 0.0)
    assert np.isclose(norm[3, 0], np.log(10.0))
    # Original array is not mutated in place
    assert raw[0, 0] == 0.0


def test_reddit_v2_sliding_window_labels(tmp_path):
    """v2 generate_aggregate_labels must aggregate a full 7-day sliding window."""
    script_path = Path(__file__).resolve().parents[1] / "tgb" / "datasets" / "dataset_scripts" / "tgbn-reddit.py"
    spec = importlib.util.spec_from_file_location("tgbn_reddit_script", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    day = 86400
    in_csv = tmp_path / "edges.csv"
    out_csv = tmp_path / "labels.csv"
    with open(in_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "user", "subreddit", "num_words", "score"])
        # 10 consecutive days: day 0..9, user u1 posts to sub_a on even days and sub_b on odd days
        for d in range(10):
            sub = "sub_a" if d % 2 == 0 else "sub_b"
            w.writerow([d * day, "u1", sub, 1, 1])

    mod.generate_aggregate_labels(str(in_csv), str(out_csv), days=7)

    by_ts = {}
    with open(out_csv, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            ts = int(row["ts"])
            by_ts.setdefault(ts, {})[row["subreddit"]] = float(row["weight"])

    # Day 0 window [0..6]: 4 even (sub_a), 3 odd (sub_b)
    assert np.isclose(by_ts[0]["sub_a"], 4.0 / 7.0)
    assert np.isclose(by_ts[0]["sub_b"], 3.0 / 7.0)
    # Day 1 window [1..7]: 3 even (sub_a), 4 odd (sub_b)
    assert np.isclose(by_ts[day]["sub_a"], 3.0 / 7.0)
    assert np.isclose(by_ts[day]["sub_b"], 4.0 / 7.0)
