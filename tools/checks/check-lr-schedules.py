"""Check code-02 LR compatibility, phase boundaries and optimizer integration."""

from argparse import ArgumentParser
from copy import copy
from math import isclose
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(REPO / "training/code-02-taming-3dgs"))
    from arguments import OptimizationParams
    from scene.gaussian_model import GaussianModel
    from utils.general_utils import get_expon_lr_func
    from utils.lr_schedules import get_position_lr_func

    parser = ArgumentParser()
    options_group = OptimizationParams(parser)
    options = options_group.extract(parser.parse_args([]))
    options.iterations = 10000
    scale = 2.75
    reference = get_expon_lr_func(
        options.position_lr_init * scale, options.position_lr_final * scale,
        lr_delay_mult=options.position_lr_delay_mult,
        max_steps=options.position_lr_max_steps,
    )
    exponential = get_position_lr_func(options, scale)
    assert all(exponential(step) == reference(step) for step in range(-1, 10002))
    legacy = copy(options)
    del legacy.position_lr_schedule
    assert get_position_lr_func(legacy, scale)(321) == reference(321)

    options.position_lr_schedule = "warmup_hold_decay"
    curve = get_position_lr_func(options, scale)
    peak = options.position_lr_init * scale
    assert curve(-1) == 0
    assert isclose(curve(0), peak * .1, rel_tol=1e-14)
    assert all(curve(step + 1) > curve(step) for step in range(1000))
    assert all(curve(step) == peak for step in range(1000, 3001))
    assert all(curve(step + 1) < curve(step) for step in range(3000, 10000))
    assert isclose(curve(10000), reference(10000), rel_tol=1e-14)
    assert curve(10001) == curve(10000)
    assert isclose(curve(999.999), peak, rel_tol=1e-6)
    assert isclose(curve(3000.001), peak, rel_tol=1e-6)

    class Optimizer:
        def __init__(self):
            self.param_groups = [{"name": "xyz", "lr": 0}, {"name": "f_dc", "lr": .0025},
                                 {"name": "f_rest", "lr": .000125},
                                 {"name": "opacity", "lr": .025}, {"name": "scaling", "lr": .005},
                                 {"name": "rotation", "lr": .001}]

    model = GaussianModel(3, "sparse_adam")
    model.pretrained_exposures = {}
    model.optimizer = Optimizer()
    model.xyz_scheduler_args = curve
    before = [row.copy() for row in model.optimizer.param_groups[1:]]
    for step in [1, 1000, 3000, 10000]:
        actual = model.update_learning_rate(step)
        assert actual == model.optimizer.param_groups[0]["lr"] == curve(step)
        assert model.optimizer.param_groups[1:] == before

    invalid = [
        ("position_lr_schedule", "unknown"),
        ("position_lr_warmup_steps", 0),
        ("position_lr_hold_steps", -1),
        ("position_lr_hold_steps", 9000),
        ("position_lr_start_mult", 0),
        ("position_lr_start_mult", 1.1),
        ("position_lr_start_mult", float("nan")),
        ("position_lr_init", 0),
        ("position_lr_init", float("inf")),
        ("position_lr_final", .001),
        ("position_lr_final", -1),
        ("position_lr_max_steps", 0),
    ]
    for key, value in invalid:
        invalid_options = copy(options)
        setattr(invalid_options, key, value)
        try:
            get_position_lr_func(invalid_options, scale)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid schedule accepted: {key}={value}")
    print("Position LR compatibility/boundary/optimizer/validation checks passed.")


if __name__ == "__main__":
    main()
