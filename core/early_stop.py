"""遇到非有限指标或定位性能持续大幅下降时停止训练。"""

import math


def collapse_reason(history, start_step=400, patience=3):
    if not history:
        return None
    for key in ('map', 'recall'):
        if not math.isfinite(history[-1][key]):
            return 'nonfinite_' + key
    if not start_step or history[-1]['step'] < start_step:
        return None
    if len(history) <= patience:
        return None
    earlier_metrics, recent_metrics = history[:-patience], history[-patience:]
    for key, absolute_drop in (('map', 0.02), ('recall', 0.10)):
        prior_best = max(row[key] for row in earlier_metrics)
        collapse_threshold = min(prior_best - absolute_drop, prior_best * 0.8)
        if all(row[key] <= collapse_threshold for row in recent_metrics):
            return 'sustained_' + key + '_collapse'
    return None
