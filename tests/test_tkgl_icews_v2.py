import csv
import numpy as np
import pandas as pd

from tgb.datasets.tkgl_icews.tkgl_icews import (
    normalize_cameo_code,
    remap_v1_to_v2,
)
from tgb.utils.utils import add_inverse_quadruples


def test_normalize_cameo_code():
    assert normalize_cameo_code("042") == normalize_cameo_code("42") == "42"
    assert normalize_cameo_code("0841") == normalize_cameo_code("841") == "841"
    assert normalize_cameo_code("010") == normalize_cameo_code("10") == "10"
    assert normalize_cameo_code("13y") == normalize_cameo_code("137") == "137"
    assert normalize_cameo_code(" 051 ") == "51"


def test_remap_v1_to_v2_collapses_duplicates(tmp_path):
    v1_map = tmp_path / "v1_map.csv"
    v1_edges = tmp_path / "v1_edges.csv"
    v2_map = tmp_path / "v2_map.csv"
    v2_edges = tmp_path / "v2_edges.csv"

    with open(v1_map, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_id", "type"])
        w.writerow(["042", 0])
        w.writerow(["137", 1])
        w.writerow(["42", 2])
        w.writerow(["13y", 3])

    with open(v1_edges, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "head", "tail", "relation_type"])
        w.writerow([100, 1, 2, 0])
        w.writerow([100, 1, 2, 2])  # duplicate of (1, 2, 042) at same timestamp
        w.writerow([200, 3, 4, 3])  # 13y -> 137

    canonical_map, old_to_new = remap_v1_to_v2(
        str(v1_edges), str(v1_map), str(v2_edges), str(v2_map)
    )
    assert len(canonical_map) == 2
    assert old_to_new[0] == old_to_new[2]
    assert old_to_new[1] == old_to_new[3]

    with open(v2_edges, "r") as f:
        rows = list(csv.reader(f))
    # Header + 2 unique edges (duplicate at ts=100 collapsed)
    assert len(rows) == 3
    assert int(rows[2][3]) == old_to_new[1]


def test_add_inverse_quadruples_no_collision_noncontiguous():
    df = pd.DataFrame(
        {
            "u": [0, 1, 2],
            "i": [1, 2, 3],
            "ts": [10, 20, 30],
            "idx": [0, 1, 2],
            "w": [1.0, 1.0, 1.0],
            "edge_type": [0, 2, 5],  # non-contiguous: unique=3, max+1=6
        }
    )
    out = add_inverse_quadruples(df)
    fwd = set(out["edge_type"].iloc[:3].tolist())
    inv = set(out["edge_type"].iloc[3:].tolist())
    assert fwd.isdisjoint(inv)
    assert inv == {6, 8, 11}
