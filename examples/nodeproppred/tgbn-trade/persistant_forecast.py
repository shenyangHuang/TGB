"""
Persistent forecast baseline for the node property prediction task.
Predicts the last released (window-closed) label for each node.
"""

import timeit
import numpy as np
from torch_geometric.loader import TemporalDataLoader

# local imports
from tgb.nodeproppred.dataset import LabelReleaseQueue
from tgb.nodeproppred.dataset_pyg import PyGNodePropPredDataset
from modules.heuristics import PersistantForecaster
from tgb.nodeproppred.evaluate import Evaluator


device = "cpu"

name = "tgbn-trade"
dataset = PyGNodePropPredDataset(name=name, root="datasets")
num_classes = dataset.num_classes
data = dataset.get_TemporalData()
data = data.to(device)

eval_metric = dataset.eval_metric
forecaster = PersistantForecaster(num_classes)
label_queue = LabelReleaseQueue(dataset.label_window)
evaluator = Evaluator(name=name)

train_data = data[dataset.train_mask]
val_data = data[dataset.val_mask]
test_data = data[dataset.test_mask]

batch_size = 200

train_loader = TemporalDataLoader(train_data, batch_size=batch_size)
val_loader = TemporalDataLoader(val_data, batch_size=batch_size)
test_loader = TemporalDataLoader(test_data, batch_size=batch_size)


def _score_label_batch(label_tuple):
    label_ts, label_srcs, labels = label_tuple
    cur_t = int(label_ts[0].item())
    label_srcs_np = label_srcs.numpy()
    labels_np = labels.numpy()

    # Only release previously observed labels whose window [ts, ts + label_window) has closed
    for _, q_srcs, q_labels in label_queue.release_ready(cur_t):
        for i in range(q_srcs.shape[0]):
            forecaster.update_dict(q_srcs[i], q_labels[i])

    preds = [forecaster.query_dict(label_srcs_np[i]) for i in range(label_srcs_np.shape[0])]
    np_pred = np.stack(preds, axis=0)
    input_dict = {
        "y_true": labels_np,
        "y_pred": np_pred,
        "eval_metric": [eval_metric],
    }
    score = evaluator.eval(input_dict)[eval_metric]

    # Defer releasing this label until its window closes
    label_queue.enqueue(cur_t, label_srcs_np, labels_np)
    return score


def test_n_upate(loader, flush_all: bool = False):
    num_label_ts = 0
    total_score = 0.0
    last_t = None

    for batch in loader:
        batch = batch.to(device)
        last_t = int(batch.t[-1].item())
        for _, label_tuple in dataset.iter_label_steps(batch.t):
            if label_tuple is None:
                continue
            total_score += _score_label_batch(label_tuple)
            num_label_ts += 1

    # Score any remaining labels in this split (including the final label timestamp)
    max_t = None if flush_all else last_t
    for label_tuple in dataset.flush_remaining_labels(max_t=max_t):
        total_score += _score_label_batch(label_tuple)
        num_label_ts += 1

    metric_dict = {}
    metric_dict[eval_metric] = total_score / num_label_ts if num_label_ts > 0 else 0.0
    return metric_dict


"""
train, val and test for one epoch only
"""

start_time = timeit.default_timer()
metric_dict = test_n_upate(train_loader)
print(metric_dict)
print(
    "Persistent forecast on Training takes--- %s seconds ---"
    % (timeit.default_timer() - start_time)
)

start_time = timeit.default_timer()
val_dict = test_n_upate(val_loader)
print(val_dict)
print(
    "Persistent forecast on validation takes--- %s seconds ---"
    % (timeit.default_timer() - start_time)
)

start_time = timeit.default_timer()
test_dict = test_n_upate(test_loader, flush_all=True)
print(test_dict)
print(
    "Persistent forecast on Test takes--- %s seconds ---"
    % (timeit.default_timer() - start_time)
)
dataset.reset_label_time()
