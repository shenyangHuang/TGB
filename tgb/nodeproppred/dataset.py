from typing import Optional, Dict, Any, Tuple, Iterator, List
from collections import deque
import os
import os.path as osp
import numpy as np
import pandas as pd
import zipfile
import requests
from clint.textui import progress

from tgb.utils.info import (
    PROJ_DIR,
    DATA_URL_DICT,
    DATA_NUM_CLASSES,
    DATA_VERSION_DICT,
    DATA_EVAL_METRIC_DICT,
    DATA_LABEL_WINDOW_DICT,
    BColors,
)
from tgb.utils.utils import save_pkl, load_pkl, vprint
from tgb.utils.pre_process import (
    load_label_dict,
    load_edgelist_sr,
    load_edgelist_token,
    load_edgelist_datetime,
    load_trade_label_dict,
    load_edgelist_trade,
)


CACHE_FORMAT_VERSION = 2


def normalize_token_edge_feat(edge_feat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    r"""
    Apply log normalization to tgbn-token edge weights (column 0) in one place,
    guarding against non-positive weights (w <= 0) to avoid -inf / NaN.
    """
    edge_feat = np.asarray(edge_feat, dtype=np.float64).copy()
    edge_feat[:, 0] = np.log(np.maximum(edge_feat[:, 0], eps))
    return edge_feat


class LabelReleaseQueue:
    r"""
    Buffers ground-truth node labels and only releases them to label-based
    methods (e.g., Persistent Forecast, EMA / MovingAverage, label-memory
    models) once their label window [ts, ts + label_window) has closed.
    """

    def __init__(self, label_window: int) -> None:
        self.label_window = int(label_window)
        self._queue: deque = deque()

    def enqueue(self, ts: int, node_ids: np.ndarray, labels: np.ndarray) -> None:
        self._queue.append((int(ts), node_ids, labels))

    def release_ready(self, cur_t: int) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        r"""
        Pop and return all queued (ts, node_ids, labels) whose window has closed
        by `cur_t`, i.e., `ts + label_window <= cur_t`.
        """
        ready = []
        while self._queue and (self._queue[0][0] + self.label_window <= cur_t):
            ready.append(self._queue.popleft())
        return ready

    def clear(self) -> None:
        self._queue.clear()


class NodePropPredDataset(object):
    def __init__(
        self,
        name: str,
        root: str = "datasets",
        meta_dict: Optional[dict] = None,
        preprocess: Optional[bool] = True,
        download: Optional[bool] = True, 
    ) -> None:
        r"""Dataset class for the node property prediction task. Stores meta information about each dataset such as evaluation metrics etc.
        also automatically pre-processes the dataset.
        [!] node property prediction datasets requires the following:
        self.meta_dict["fname"]: path to the edge list file
        self.meta_dict["nodefile"]: path to the node label file

        Parameters:
            name: name of the dataset
            root: root directory to store the dataset folder
            meta_dict: dictionary containing meta information about the dataset, should contain key 'dir_name' which is the name of the dataset folder
            preprocess: whether to pre-process the dataset
            download: whether to download the dataset or not (default: True)
        Returns:
            None
        """
        self.name = name  ## original name
        # check if dataset url exist
        if self.name in DATA_URL_DICT:
            self.url = DATA_URL_DICT[self.name]
        else:
            self.url = None

        # check if the evaluatioin metric are specified
        if self.name in DATA_EVAL_METRIC_DICT:
            self.metric = DATA_EVAL_METRIC_DICT[self.name]
        else:
            self.metric = None
            raise ValueError(f"Dataset {self.name} default evaluation metric not found, it is not supported yet.")

        root = PROJ_DIR + root

        if meta_dict is None:
            self.dir_name = "_".join(name.split("-"))  ## replace hyphen with underline
            meta_dict = {"dir_name": self.dir_name}
        else:
            self.dir_name = meta_dict["dir_name"]
        self.root = osp.join(root, self.dir_name)
        self.meta_dict = meta_dict
        if "fname" not in self.meta_dict:
            self.meta_dict["fname"] = self.root + "/" + self.name + "_edgelist.csv"
            self.meta_dict["nodefile"] = self.root + "/" + self.name + "_node_labels.csv"

         #! version check
        self.version_passed = True
        self._version_check()

        self._num_classes = DATA_NUM_CLASSES[self.name]

        # initialize
        self._node_feat = None
        self._edge_feat = None
        self._full_data = None

        if download:
            self.download()
        else:
            if osp.exists(self.meta_dict["fname"]):
                dir_name = self.meta_dict["fname"]
                vprint(f"files found in {dir_name}")
            else:
                dir_name = self.meta_dict["fname"]
                raise FileNotFoundError(f"Directory not found at {dir_name}, please download the dataset")
            
        # check if the root directory exists, if not create it
        if osp.isdir(self.root):
            vprint("Dataset directory is ", self.root)
        else:
            raise FileNotFoundError(f"Directory not found at {self.root}")

        if preprocess:
            self.pre_process()

        self.label_ts_idx = 0  # index for which node lables to return now

    def _version_check(self) -> None:
        r"""Implement Version checks for dataset files
        updates the file names based on the current version number
        prompt the user to download the new version via self.version_passed variable
        """
        if (self.name in DATA_VERSION_DICT):
            version = DATA_VERSION_DICT[self.name]
        else:
            raise ValueError(f"Dataset {self.name} version number not found.")
        
        if (version > 1):
            #* check if current version is outdated
            self.meta_dict["fname"] = self.root + "/" + self.name + "_edgelist_v" + str(int(version)) + ".csv"
            self.meta_dict["nodefile"] = self.root + "/" + self.name + "_node_labels_v" + str(int(version)) + ".csv"
            
            if (not osp.exists(self.meta_dict["fname"])):
                vprint(f"Dataset {self.name} version {int(version)} not found, Please download the latest version of the dataset.")
                self.version_passed = False
                return None

    def download(self) -> None:
        r"""
        downloads this dataset from url
        check if files are already downloaded
        Returns:
            None
        """
        # check if the file already exists
        if osp.exists(self.meta_dict["fname"]) and osp.exists(
            self.meta_dict["nodefile"]
        ):
            dir_name = self.meta_dict["fname"]
            vprint(f"files found in {dir_name}")
            return

        else:
            vprint(
                f"{BColors.WARNING}Download started, this might take a while . . . {BColors.ENDC}"
            )
            vprint(f"Dataset title: {self.name}")

            if self.url is None:
                raise ValueError(f"Dataset {self.name} url not found, download not supported yet.")
            else:
                r = requests.get(self.url, stream=True)
                if osp.isdir(self.root):
                    vprint("Dataset directory is ", self.root)
                else:
                    os.makedirs(self.root)
                path_download = self.root + "/" + self.name + ".zip"
                print(f"downloading Dataset: {self.name} to {path_download}")
                with open(path_download, "wb") as f:
                    total_length = int(r.headers.get("content-length"))
                    for chunk in progress.bar(
                        r.iter_content(chunk_size=1024),
                        expected_size=(total_length / 1024) + 1,
                    ):
                        if chunk:
                            f.write(chunk)
                            f.flush()
                # for unzipping the file
                with zipfile.ZipFile(path_download, "r") as zip_ref:
                    zip_ref.extractall(self.root)
                vprint(f"{BColors.OKGREEN}Download completed {BColors.ENDC}")
          

    def generate_processed_files(
        self,
    ) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
        r"""
        returns an edge list of pandas data frame
        Returns:
            df: pandas data frame storing the temporal edge list
            node_label_dict: dictionary with key as timestamp and item as dictionary of node labels
        """
        version = int(DATA_VERSION_DICT.get(self.name, 1))
        cache_tag = f"v{version}_c{CACHE_FORMAT_VERSION}"
        OUT_DF = self.root + "/" + f"ml_{self.name}_{cache_tag}.pkl"
        OUT_NODE_DF = self.root + "/" + f"ml_{self.name}_{cache_tag}_node.pkl"
        OUT_LABEL_DF = self.root + "/" + f"ml_{self.name}_{cache_tag}_label.pkl"
        OUT_EDGE_FEAT = self.root + "/" + f"ml_{self.name}_{cache_tag}_edge.pkl"

        # * logic for large datasets, as node label file is too big to store on disc
        if self.name == "tgbn-reddit" or self.name == "tgbn-token":
            if osp.exists(OUT_DF) and osp.exists(OUT_NODE_DF) and osp.exists(OUT_EDGE_FEAT) and osp.exists(OUT_LABEL_DF):
                df = pd.read_pickle(OUT_DF)
                edge_feat = load_pkl(OUT_EDGE_FEAT)
                node_ids = load_pkl(OUT_NODE_DF)
                labels_dict = load_pkl(OUT_LABEL_DF)
                node_label_dict = load_label_dict(
                    self.meta_dict["nodefile"], node_ids, labels_dict
                )
                return df, node_label_dict, edge_feat

        # * load the preprocessed file if possible
        if osp.exists(OUT_DF) and osp.exists(OUT_NODE_DF) and osp.exists(OUT_EDGE_FEAT):
            vprint(f"loading processed file from {OUT_DF}, edge features from {OUT_EDGE_FEAT}, node info from {OUT_NODE_DF}.")
            df = pd.read_pickle(OUT_DF)
            node_label_dict = load_pkl(OUT_NODE_DF)
            edge_feat = load_pkl(OUT_EDGE_FEAT)
        else:  # * process the file
            vprint("file not processed, generating processed file")
            if self.name == "tgbn-reddit":
                df, edge_feat, node_ids, labels_dict = load_edgelist_sr(
                    self.meta_dict["fname"], label_size=self._num_classes
                )
            elif self.name == "tgbn-token":
                df, edge_feat, node_ids, labels_dict = load_edgelist_token(
                    self.meta_dict["fname"], label_size=self._num_classes
                )
                vprint("applying log normalization for weights in tgbn-token")
                edge_feat = normalize_token_edge_feat(edge_feat)
            elif self.name == "tgbn-genre":
                df, edge_feat, node_ids, labels_dict = load_edgelist_datetime(
                    self.meta_dict["fname"], label_size=self._num_classes
                )
            elif self.name == "tgbn-trade":
                df, edge_feat, node_ids = load_edgelist_trade(
                    self.meta_dict["fname"], label_size=self._num_classes
                )

            df.to_pickle(OUT_DF)
            save_pkl(edge_feat, OUT_EDGE_FEAT)

            if self.name == "tgbn-trade":
                node_label_dict = load_trade_label_dict(
                    self.meta_dict["nodefile"], node_ids
                )
            else:
                node_label_dict = load_label_dict(
                    self.meta_dict["nodefile"], node_ids, labels_dict
                )

            if (
                self.name != "tgbn-reddit" and self.name != "tgbn-token"
            ):  # don't save subreddits on disc, the node label file is too big
                save_pkl(node_label_dict, OUT_NODE_DF)
            else:
                save_pkl(node_ids, OUT_NODE_DF)
                save_pkl(labels_dict, OUT_LABEL_DF)
            
            vprint("file processed and saved")
        return df, node_label_dict, edge_feat

    def pre_process(self) -> None:
        """
        Pre-process the dataset and generates the splits, must be run before dataset properties can be accessed
        Returns:
            None
        """
        # first check if all files exist
        if ("fname" not in self.meta_dict) or ("nodefile" not in self.meta_dict):
            raise Exception("meta_dict does not contain all required filenames")

        df, node_label_dict, edge_feat = self.generate_processed_files()
        sources = np.array(df["u"])
        destinations = np.array(df["i"])
        timestamps = np.array(df["ts"])
        edge_idxs = np.array(df["idx"])
        edge_label = np.ones(sources.shape[0])
        #self._edge_feat = np.array(df["w"])
        self._edge_feat = edge_feat

        full_data = {
            "sources": sources,
            "destinations": destinations,
            "timestamps": timestamps,
            "edge_idxs": edge_idxs,
            "edge_feat": self._edge_feat,
            "edge_label": edge_label,
            "node_label_dict": node_label_dict,
        }
        self._full_data = full_data

        # storing the split masks
        _train_mask, _val_mask, _test_mask = self.generate_splits(full_data)

        self._train_mask = _train_mask
        self._val_mask = _val_mask
        self._test_mask = _test_mask

        self.label_dict = node_label_dict
        self.label_ts = np.array(list(node_label_dict.keys()))
        self.label_ts = np.sort(self.label_ts)

    def generate_splits(
        self,
        full_data: Dict[str, Any],
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""
        Generates train, validation, and test splits from the full dataset
        Parameters:
            full_data: dictionary containing the full dataset
            val_ratio: ratio of validation data
            test_ratio: ratio of test data
        Returns:
            train_mask: boolean mask for training data
            val_mask: boolean mask for validation data
            test_mask: boolean mask for test data
        """
        val_time, test_time = list(
            np.quantile(
                full_data["timestamps"],
                [(1 - val_ratio - test_ratio), (1 - test_ratio)],
            )
        )
        timestamps = full_data["timestamps"]
        train_mask = timestamps <= val_time
        val_mask = np.logical_and(timestamps <= test_time, timestamps > val_time)
        test_mask = timestamps > test_time

        return train_mask, val_mask, test_mask

    def find_next_labels_batch(
        self,
        cur_t: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""
        this returns the node labels closest to cur_t (for that given day)
        Parameters:
            cur_t: current timestamp of the batch of edges
        Returns:
            ts: timestamp of the node labels
            source_idx: node ids
            labels: the stacked label vectors
        """
        if self.label_ts_idx >= (self.label_ts.shape[0]):
            # for query that are after the last batch of labels
            return None
        else:
            ts = self.label_ts[self.label_ts_idx]

        if cur_t >= ts:
            self.label_ts_idx += 1  # move to the next ts
            # {ts: {node_id: label_vec}}
            node_ids = np.array(list(self.label_dict[ts].keys()))

            node_labels = []
            for key in self.label_dict[ts]:
                node_labels.append(np.array(self.label_dict[ts][key]))
            node_labels = np.stack(node_labels, axis=0)
            label_ts = np.full(node_ids.shape[0], ts, dtype="int")
            return (label_ts, node_ids, node_labels)
        else:
            return None

    def iter_label_steps(
        self,
        batch_t: np.ndarray,
    ) -> Iterator[Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]:
        r"""
        Leak-free label scheduler for a batch of edge timestamps `batch_t`.

        For each label timestamp `ts <= batch_t[-1]`, yields:
            `(pre_mask, label_tuple)`
        where `pre_mask` selects only the not-yet-consumed edges in the batch
        with `t < ts`. After all label timestamps up to `batch_t[-1]` have been
        yielded, yields `(remaining_mask, None)` if any edges remain in the batch.
        """
        batch_t = np.asarray(batch_t)
        if batch_t.shape[0] == 0:
            return
        batch_end = int(batch_t[-1])
        consumed = np.zeros(batch_t.shape[0], dtype=bool)

        while (
            self.label_ts_idx < self.label_ts.shape[0]
            and int(self.label_ts[self.label_ts_idx]) <= batch_end
        ):
            ts = int(self.label_ts[self.label_ts_idx])
            pre_mask = (~consumed) & (batch_t < ts)
            consumed |= pre_mask
            label_tuple = self.find_next_labels_batch(ts)
            yield pre_mask, label_tuple

        remaining_mask = ~consumed
        if np.any(remaining_mask):
            yield remaining_mask, None

    def flush_remaining_labels(
        self,
        max_t: Optional[int] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        r"""
        Yield any remaining label batches (up to `max_t` if provided, else all
        remaining) so the final label timestamp of a split is never dropped.
        """
        while self.label_ts_idx < self.label_ts.shape[0]:
            ts = int(self.label_ts[self.label_ts_idx])
            if max_t is not None and ts > max_t:
                break
            label_tuple = self.find_next_labels_batch(ts)
            if label_tuple is not None:
                yield label_tuple

    @property
    def label_window(self) -> int:
        r"""
        Length of the label aggregation window in dataset timestamp units.
        """
        return DATA_LABEL_WINDOW_DICT[self.name]

    def reset_label_time(self) -> None:
        r"""
        reset the pointer for node label once the entire dataset has been iterated once
        Returns:
            None
        """
        self.label_ts_idx = 0

    def return_label_ts(self) -> int:
        """
        return the current label timestamp that the pointer is at
        Returns:
            ts: int, the timestamp of the node labels
        """
        if (self.label_ts_idx >= self.label_ts.shape[0]):
            return self.label_ts[-1]
        else:
            return self.label_ts[self.label_ts_idx]

    @property
    def num_classes(self) -> int:
        """
        number of classes in the node label
        Returns:
            num_classes: int, number of classes
        """
        return self._num_classes

    @property
    def eval_metric(self) -> str:
        """
        the official evaluation metric for the dataset, loaded from info.py
        Returns:
            eval_metric: str, the evaluation metric
        """
        return self.metric

    # TODO not sure needed, to be removed
    @property
    def node_feat(self) -> Optional[np.ndarray]:
        r"""
        Returns the node features of the dataset with dim [N, feat_dim]
        Returns:
            node_feat: np.ndarray, [N, feat_dim] or None if there is no node feature
        """
        return self._node_feat

    # TODO not sure needed, to be removed
    @property
    def edge_feat(self) -> Optional[np.ndarray]:
        r"""
        Returns the edge features of the dataset with dim [E, feat_dim]
        Returns:
            edge_feat: np.ndarray, [E, feat_dim] or None if there is no edge feature
        """
        return self._edge_feat
    
    @property
    def node_label_dict(self) -> Dict[int, Dict[int, Any]]:
        r"""
        Returns the node label dictionary of the dataset with {timestamp: {node_id: label_vec}}
        Returns:
            label_dict: Dict[int, Dict[int, Any]], the node label dictionary
        """
        return self.label_dict

    @property
    def full_data(self) -> Dict[str, Any]:
        r"""
        the full data of the dataset as a dictionary with keys: 'sources', 'destinations', 'timestamps', 'edge_idxs', 'edge_feat', 'w', 'edge_label',

        Returns:
            full_data: Dict[str, Any]
        """
        if self._full_data is None:
            raise ValueError(
                "dataset has not been processed yet, please call pre_process() first"
            )
        return self._full_data

    @property
    def train_mask(self) -> np.ndarray:
        r"""
        Returns the train mask of the dataset
        Returns:
            train_mask
        """
        if self._train_mask is None:
            raise ValueError("training split hasn't been loaded")
        return self._train_mask

    @property
    def val_mask(self) -> np.ndarray:
        r"""
        Returns the validation mask of the dataset
        Returns:
            val_mask: Dict[str, Any]
        """
        if self._val_mask is None:
            raise ValueError("validation split hasn't been loaded")

        return self._val_mask

    @property
    def test_mask(self) -> np.ndarray:
        r"""
        Returns the test mask of the dataset:
        Returns:
            test_mask: Dict[str, Any]
        """
        if self._test_mask is None:
            raise ValueError("test split hasn't been loaded")

        return self._test_mask


def main():
    # download files
    name = "tgbn-trade" 
    dataset = NodePropPredDataset(name=name, root="datasets", preprocess=True)

    dataset.node_feat
    dataset.edge_feat  # not the edge weights
    dataset.full_data
    dataset.full_data["edge_idxs"]
    dataset.full_data["sources"]
    dataset.full_data["destinations"]
    dataset.full_data["timestamps"]
    dataset.full_data["y"]

    train_data = dataset.full_data[dataset.train_mask]
    val_data = dataset.full_data[dataset.val_mask]
    test_data = dataset.full_data[dataset.test_mask]


if __name__ == "__main__":
    main()
