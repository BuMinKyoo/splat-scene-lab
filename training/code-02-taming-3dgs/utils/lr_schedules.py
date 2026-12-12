"""Position learning-rate schedules for code-02 experiments."""

from math import exp, isfinite, log
from utils.general_utils import get_expon_lr_func


def get_position_lr_func(options, spatial_lr_scale):
    reference = get_expon_lr_func(
        lr_init=options.position_lr_init * spatial_lr_scale,
        lr_final=options.position_lr_final * spatial_lr_scale,
        lr_delay_mult=options.position_lr_delay_mult,
        max_steps=options.position_lr_max_steps,
    )
    mode = getattr(options, "position_lr_schedule", "exponential")
    if mode == "exponential":
        return reference
    if mode != "warmup_hold_decay":
        raise ValueError(f"Unknown position LR schedule: {mode}")

    total = options.iterations
    warmup = options.position_lr_warmup_steps
    hold = options.position_lr_hold_steps
    start_mult = options.position_lr_start_mult
    if not (warmup > 0 and hold >= 0 and total > warmup + hold):
        raise ValueError("Require warmup > 0, hold >= 0, and iterations > warmup + hold")
    if not (0 < start_mult <= 1):
        raise ValueError("position_lr_start_mult must be in (0, 1]")
    peak = options.position_lr_init * spatial_lr_scale
    if not (isfinite(peak) and peak > 0 and isfinite(options.position_lr_final)
            and options.position_lr_final > 0 and options.position_lr_max_steps > 0):
        raise ValueError("Warmup/hold/decay requires positive finite rates and max_steps > 0")
    final = float(reference(total))
    if not (isfinite(peak) and isfinite(final) and 0 < final <= peak):
        raise ValueError("Warmup/hold/decay requires finite rates with 0 < final <= peak")

    def schedule(step):
        if step < 0:
            return 0.0
        if step < warmup:
            return peak * (start_mult + (1 - start_mult) * step / warmup)
        if step <= warmup + hold:
            return peak
        progress = min((step - warmup - hold) / (total - warmup - hold), 1.0)
        return exp(log(peak) * (1 - progress) + log(final) * progress)

    return schedule
