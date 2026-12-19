"""Estimate remaining Colab work from the single-video GPU pilot."""
import math


def estimate(steps, rate, available, seconds, elapsed, peak, val_size, test_size):
    if type(steps) is not int or steps < 1 or len(seconds) != 3:
        raise ValueError("Expected a positive step count and three pilot updates")
    if not all(math.isfinite(x) and x > 0 for x in
               [rate, available, elapsed, peak, val_size, test_size, *seconds]):
        raise ValueError("Check Colab rate, remaining units, split sizes and GPU pilot")
    overhead = elapsed - sum(seconds)
    if overhead <= 0:
        raise ValueError("Pilot elapsed time must include validation")
    # Each optimizer step accumulates gradients over eight videos.
    per_run = steps * 8 * max(seconds) + math.ceil(steps / 20) * overhead
    extra = 3 * overhead * (1 + test_size / val_size)
    hours = (3 * per_run + extra) * 1.25 / 3600
    return dict(steps=steps, units_per_hour=rate, available_units=available,
                pilot_peak_gib=peak / 2**30, hours_per_run=per_run / 3600,
                units_per_run=per_run * rate / 3600, extra_eval_hours=extra / 3600,
                margin=0.25, total_hours=hours, total_units=hours * rate,
                fits=hours * rate < available)

