# Changelog

All notable changes to `py-tgb` and TGB datasets are documented here.

## [Unreleased]

### `tgbn-*` Temporal Leakage Fixes & v2 Labels (#142, PR #143)
- **Datasets affected:** `tgbn-trade`, `tgbn-genre`, `tgbn-reddit`, `tgbn-token`
- **Dataset version bump:** `1` -> `2` (`DATA_VERSION_DICT` and `DATA_URL_DICT` updated to `*-v2.zip`)
- **What changed:**
  - **Library-level leak-free scheduling:** Added `iter_label_steps(batch_t)`, `flush_remaining_labels()`, and `dataset.label_window` (`DATA_LABEL_WINDOW_DICT`: `1` year for `tgbn-trade`; `7 * 86400` s for `tgbn-genre`, `tgbn-reddit`, `tgbn-token`) to `NodePropPredDataset` and `PyGNodePropPredDataset`. Every prediction at timestamp `ts` now strictly processes only edges with `t < ts` first, handles multiple label timestamps within a single batch, and never drops the final label timestamp.
  - **Delayed label release for label-based methods:** Added `LabelReleaseQueue(label_window)` so label-based baselines (Persistent Forecast, EMA / `MovingAverage`, label-memory models) only receive ground-truth labels once their window `[ts, ts + label_window)` has closed (`cur_t >= ts + label_window`).
  - **v2 sliding-window labels:** Fixed `generate_aggregate_labels` in `tgbn-reddit.py`, `tgbn-token.py`, and `tgbn-genre.py` to compute a true 7-day sliding window stepped by 1 day (v1 cleared its accumulator on emit while advancing by 1 day, causing all labels after the first to cover ~1 day shifted 5-6 days ahead, and `tgbn-genre` also had day-of-month comparison and missing per-user reset bugs). Regenerated `*_node_labels_v2.csv` and `*-v2.zip` archives.
  - **`tgbn-token` feature consistency:** Applied log normalization (`normalize_token_edge_feat`, guarding `w <= 0`) once before saving to disk and versioned cache filenames (`v2_c2`), so first load and cached load return identical `edge_feat`.
  - **Example scripts & heuristics:** Updated all 16 `examples/nodeproppred/tgbn-*` scripts (`tgn.py`, `dyrep.py`, `persistant_forecast.py`, `moving_average.py`) to use `iter_label_steps`, dataset split masks (`train_mask`/`val_mask`/`test_mask`), `flush_remaining_labels`, and `LabelReleaseQueue`. Documented `MovingAverage` as an Exponential Moving Average (EMA, `alpha = 1 / window`).
  - **Tests:** Added regression tests in `tests/test_tgbn_leakage.py`.
- **What users must do:**
  - Upgrade `py-tgb` and allow the loader to download the `*-v2.zip` archives (existing v1 caches are automatically bypassed via versioned cache keys).
  - Update custom training/evaluation loops to use `dataset.iter_label_steps(batch.t)` (and `LabelReleaseQueue` for label-based methods).
  - Treat v1 `tgbn-*` leaderboard numbers as legacy.
- **Credits:** Wang et al. (2026), *Temporal Leakage Distorts the TGB Node Affinity Leaderboard: A Point-in-Time Audit* (arXiv:2611.30289).

### TKG Timestamp Ordering (#134, PR #138)
- **Datasets affected:** `tkgl-icews`, `tkgl-polecat`, `tkgl-smallpedia`, `tkgl-wikidata`, `tkgl-yago`
- **Dataset version bump:** None (loader-only fix; existing negative sample files remain valid)
- **What changed:**
  - Stable-sorted edges by timestamp after `add_inverse_quadruples` in both numpy and PyG paths so forward and inverse edges are monotonically ordered by time (`np.all(np.diff(t) >= 0)`).
- **What users must do:**
  - Upgrade `py-tgb`; rerun any order-sensitive `tkgl-*` methods.
- **Credits:** Reporter of #134.

### EdgeBank Per-Timestamp Batching (#133, PR #135, #141, PR #140)
- **Datasets affected:** `thgl-forum`, `thgl-github`, `thgl-myket`, `thgl-software`, `tkgl-icews`, `tkgl-polecat`, `tkgl-smallpedia`, `tkgl-wikidata`, `tkgl-yago`
- **Dataset version bump:** None (example scripts only)
- **What changed:**
  - Updated EdgeBank example scripts to batch without crossing timestamp boundaries (`make_batches`) and defer `edgebank.update_memory(...)` until advancing to a strictly larger timestamp, preventing same-timestamp edge leakage.
  - Updated the TKG leaderboard (`leader_tkg`) with the fixed EdgeBank numbers.
- **Credits:** Julia (#133, PR #135).
