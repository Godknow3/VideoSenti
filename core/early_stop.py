"""Stop sustained localization collapse; plateau alone is not a stop condition."""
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
    prior, recent = history[:-patience], history[-patience:]
    for key, absolute_drop in (('map', .02), ('recall', .10)):
        best = max(row[key] for row in prior)
        threshold = min(best - absolute_drop, best * .8)
        if all(row[key] <= threshold for row in recent):
            return 'sustained_' + key + '_collapse'
    return None
