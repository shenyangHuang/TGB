"""
Tests for timestamp ordering and feature/mask alignment in ``LinkPropPredDataset``.
"""
import numpy as np
import pandas as pd
import pytest

from tgb.linkproppred.dataset import LinkPropPredDataset


def _make_stub_dataset(name: str, df: pd.DataFrame, edge_feat: np.ndarray):
    """Build a minimal LinkPropPredDataset bypassing disk I/O for unit testing."""
    ds = object.__new__(LinkPropPredDataset)
    ds.name = name
    ds.generate_processed_files = lambda: (df, edge_feat, None)
    return ds


def test_tkgl_pre_process_sorts_splits_and_aligns_edge_feat():
    """tkgl datasets should have monotonic timestamps in every split and aligned edge_feat."""
    df = pd.DataFrame(
        {
            "u": [0, 1, 2, 3],
            "i": [4, 5, 6, 7],
            "ts": [10, 20, 30, 40],
            "idx": [0, 1, 2, 3],
            "w": [1.0, 1.0, 1.0, 1.0],
            "edge_type": [0, 1, 0, 1],
        }
    )
    edge_feat = np.array([[10.0], [20.0], [30.0], [40.0]])
    ds = _make_stub_dataset("tkgl-smallpedia", df, edge_feat)
    ds.pre_process()

    ts = ds.full_data["timestamps"]
    assert np.all(np.diff(ts) >= 0)
    assert list(ts) == [10, 10, 20, 20, 30, 30, 40, 40]

    # Each split mask must also yield non-decreasing timestamps
    for mask in (ds.train_mask, ds.val_mask, ds.test_mask):
        split_ts = ts[mask]
        assert np.all(np.diff(split_ts) >= 0)

    # edge_feat stays aligned with the doubled and sorted edges
    assert ds.full_data["edge_feat"].shape == (8, 1)
    assert np.array_equal(ds.full_data["edge_feat"].ravel(), ts.astype(float))


def test_pre_process_asserts_monotonic_timestamps():
    """Unsorted timestamps should fail the hard assertion in pre_process."""
    df = pd.DataFrame(
        {
            "u": [0, 1],
            "i": [2, 3],
            "ts": [20, 10],
            "idx": [0, 1],
            "w": [1.0, 1.0],
        }
    )
    ds = _make_stub_dataset("tgbl-wiki", df, np.zeros((2, 1)))
    with pytest.raises(AssertionError, match="not sorted"):
        ds.pre_process()
