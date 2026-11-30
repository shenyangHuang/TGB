"""
Dynamic Link Prediction with EdgeBank
NOTE: This implementation works only based on `numpy`

Reference: 
    - https://github.com/fpour/DGB/tree/main


"""

import timeit
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import TemporalDataLoader
from tqdm import tqdm
import math
import os
import os.path as osp
from pathlib import Path
import sys
import argparse

# internal imports
tgb_modules_path = osp.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(tgb_modules_path)
from tgb.linkproppred.evaluate import Evaluator
from modules.edgebank_predictor import EdgeBankPredictor
from tgb.utils.utils import set_random_seed
from tgb.linkproppred.dataset import LinkPropPredDataset
from tgb.utils.utils import save_results

# ==================
# ==================
# ==================


def make_batches(ts, bs):
    """(start, end) ranges of at most bs edges that never cross a timestamp boundary."""
    # differences between neighbouring timestamps; 0 = same timestamp, >0 = timestamp changes
    # np.flatnonzero keeps the positions where it changes; +1 turns them into the index
    # of the first edge of each new timestamp
    cuts = np.flatnonzero(np.diff(ts)) + 1

    # add the very start (0) and the very end (len(ts)) so every timestamp group
    # has a start and an end, e.g. [0, 3, 5, 9]
    bounds = np.concatenate(([0], cuts, [len(ts)]))

    # go through the groups: a = first index of the group, b = index after its last edge
    for a, b in zip(bounds[:-1], bounds[1:]):
        # cut the group into pieces of at most bs edges; s = start index of each piece
        for s in range(a, b, bs):
            # hand out (start, end); min(...) stops the last piece at the end of the group
            yield s, min(s + bs, b)




def test(data, test_mask, neg_sampler, split_mode):
    r"""
    Evaluated the dynamic link prediction
    Evaluation happens as 'one vs. many', meaning that each positive edge is evaluated against many negative edges

    Parameters:
        data: a dataset object
        test_mask: required masks to load the test set edges
        neg_sampler: an object that gives the negative edges corresponding to each positive edge
        split_mode: specifies whether it is the 'validation' or 'test' set to correctly load the negatives
    Returns:
        perf_metric: the result of the performance evaluation
    """
    src_all = data['sources'][test_mask]
    dst_all = data['destinations'][test_mask]
    ts_all = data['timestamps'][test_mask]
    et_all = data['edge_type'][test_mask]

    # make sure the edges are sorted by timestamp, as required by the evaluation
    if not np.all(np.diff(ts_all) >= 0):
        order = np.argsort(ts_all, kind='stable')
        src_all, dst_all = src_all[order], dst_all[order]
        ts_all, et_all = ts_all[order], et_all[order]
    assert np.all(np.diff(ts_all) >= 0), "split must be sorted by time"

    perf_list, hits_list = [], []
    buf_src, buf_dst, buf_t = [], [], []   # edges of the current timestamp, not yet in memory
    cur_t = None
    total_edges_added = 0

    for start_idx, end_idx in tqdm(list(make_batches(ts_all, BATCH_SIZE))):
        t = ts_all[start_idx]
        if cur_t is not None and t > cur_t:          # reached a new timestamp: flush the old one
            # only update with the edges for timestamps smaller than the current one, so that the memory is not contaminated with future edges
            edgebank.update_memory(np.concatenate(buf_src),
                                   np.concatenate(buf_dst),
                                   np.concatenate(buf_t))
            total_edges_added += len(buf_src)
            buf_src, buf_dst, buf_t = [], [], []
            print(f"INFO: Total edges added to memory: {total_edges_added}. Current update-memory timestamp: {cur_t}. Query timestamp: {t}")
        cur_t = t

        pos_src, pos_dst = src_all[start_idx:end_idx], dst_all[start_idx:end_idx]
        pos_t, pos_edge = ts_all[start_idx:end_idx], et_all[start_idx:end_idx]
        neg_batch_list = neg_sampler.query_batch(
            pos_src, pos_dst, pos_t, pos_edge, split_mode=split_mode)
        
        for idx, neg_batch in enumerate(neg_batch_list):
            query_src = np.array([int(pos_src[idx]) for _ in range(len(neg_batch) + 1)])
            query_dst = np.concatenate([np.array([int(pos_dst[idx])]), neg_batch])

            y_pred = edgebank.predict_link(query_src, query_dst)
            # compute MRR
            input_dict = {
                "y_pred_pos": np.array([y_pred[0]]),
                "y_pred_neg": np.array(y_pred[1:]),
                "eval_metric": [metric],
            }
            results = evaluator.eval(input_dict)
            perf_list.append(results[metric])
            hits_list.append(results['hits@10'])
        buf_src.append(pos_src); buf_dst.append(pos_dst); buf_t.append(pos_t)

    # flush the last timestamp, since the memory carries over from val to test
    edgebank.update_memory(np.concatenate(buf_src),
                        np.concatenate(buf_dst),
                        np.concatenate(buf_t))
    total_edges_added += len(buf_src)
    print(f"INFO: Total edges added to memory: {total_edges_added}")

    perf_metrics = float(np.mean(perf_list))
    perf_hits = float(np.mean(hits_list))

    return perf_metrics, perf_hits

def get_args():
    parser = argparse.ArgumentParser('*** TGB: EdgeBank ***')
    parser.add_argument('-d', '--data', type=str, help='Dataset name', default='tkgl-smallpedia')
    parser.add_argument('--bs', type=int, help='Batch size', default=200)
    parser.add_argument('--k_value', type=int, help='k_value for computing ranking metrics', default=10)
    parser.add_argument('--seed', type=int, help='Random seed', default=1)
    parser.add_argument('--mem_mode', type=str, help='Memory mode', default='unlimited', choices=['unlimited', 'fixed_time_window'])
    parser.add_argument('--time_window_ratio', type=float, help='Test window ratio', default=0.15)

    try:
        args = parser.parse_args()
    except:
        parser.print_help()
        sys.exit(0)
    return args, sys.argv 

# ==================
# ==================
# ==================

start_overall = timeit.default_timer()

# set hyperparameters
args, _ = get_args()

SEED = args.seed  # set the random seed for consistency
set_random_seed(SEED)
MEMORY_MODE = args.mem_mode # `unlimited` or `fixed_time_window`
BATCH_SIZE = args.bs
K_VALUE = args.k_value
TIME_WINDOW_RATIO = args.time_window_ratio
DATA = args.data
MODEL_NAME = 'EdgeBank'



# data loading with `numpy`
dataset = LinkPropPredDataset(name=DATA, root="datasets", preprocess=True)
data = dataset.full_data  
metric = dataset.eval_metric


# get masks
train_mask = dataset.train_mask
val_mask = dataset.val_mask
test_mask = dataset.test_mask

#data for memory in edgebank
hist_src = np.concatenate([data['sources'][train_mask]])
hist_dst = np.concatenate([data['destinations'][train_mask]])
hist_ts = np.concatenate([data['timestamps'][train_mask]])

# Set EdgeBank with memory updater
edgebank = EdgeBankPredictor(
        hist_src,
        hist_dst,
        hist_ts,
        memory_mode=MEMORY_MODE,
        time_window_ratio=TIME_WINDOW_RATIO)

print("==========================================================")
print(f"============*** {MODEL_NAME}: {MEMORY_MODE}: {DATA} ***==============")
print("==========================================================")

evaluator = Evaluator(name=DATA)
neg_sampler = dataset.negative_sampler

# for saving the results...
results_path = f'{osp.dirname(osp.abspath(__file__))}/saved_results'
if not osp.exists(results_path):
    os.mkdir(results_path)
    print('INFO: Create directory {}'.format(results_path))
Path(results_path).mkdir(parents=True, exist_ok=True)
results_filename = f'{results_path}/{MODEL_NAME}_{MEMORY_MODE}_{DATA}_results.json'

# ==================================================== Test
# loading the validation negative samples
dataset.load_val_ns()

# testing ...
start_val = timeit.default_timer()
perf_metric_val, perf_hits_val = test(data, val_mask, neg_sampler, split_mode='val')
end_val = timeit.default_timer()

print(f"INFO: val: Evaluation Setting: >>> ONE-VS--ALL <<< ")
print(f"\tval: {metric}: {perf_metric_val: .4f}")
val_time = timeit.default_timer() - start_val
print(f"\tval: Elapsed Time (s): {val_time: .4f}")




# ==================================================== Test
# loading the test negative samples
dataset.load_test_ns()

# testing ...
start_test = timeit.default_timer()
perf_metric_test, perf_hits_test = test(data, test_mask, neg_sampler, split_mode='test')
end_test = timeit.default_timer()

print(f"INFO: Test: Evaluation Setting: >>>  <<< ")
print(f"\tTest: {metric}: {perf_metric_test: .4f}")
test_time = timeit.default_timer() - start_test
print(f"\tTest: Elapsed Time (s): {test_time: .4f}")

save_results({'model': MODEL_NAME,
              'memory_mode': MEMORY_MODE,
              'data': DATA,
              'run': 1,
              'seed': SEED,
              metric: perf_metric_test,
              'val_mrr': perf_metric_val,
              'test_time': test_time,
              'tot_train_val_time': test_time+val_time,
              'hits10': perf_hits_test}, 
    results_filename)

