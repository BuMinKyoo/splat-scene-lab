"""Verify vendored 3dgs_accel rendering, gradients, sparse updates and build identity."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile


REPO = Path(__file__).resolve().parents[2]


def input_case(width, height, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    n = 24
    means = (torch.rand(n, 3, generator=g) - .5) * .8
    means[:, 2] = torch.rand(n, generator=g) + 2
    means[-2] = torch.tensor([0., 0., -2.])
    means[-1] = torch.tensor([100., 100., 2.])
    return {"width": width, "height": height, "inputs": {
        "means3D": means, "means2D": torch.zeros(n, 3),
        "dc": torch.rand(n, 1, 3, generator=g) - .5,
        "shs": (torch.rand(n, 15, 3, generator=g) - .5) * .1,
        "opacities": torch.rand(n, 1, generator=g) * .4 + .3,
        "scales": torch.rand(n, 3, generator=g) * .08 + .08,
        "rotations": torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
    }}


def render_case(case):
    import torch
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from utils.graphics_utils import getProjectionMatrix
    projection = getProjectionMatrix(.01, 100., 1., 1.).transpose(0, 1).contiguous().cuda()
    settings = GaussianRasterizationSettings(
        image_height=case["height"], image_width=case["width"], tanfovx=0.5463024898437905,
        tanfovy=0.5463024898437905, bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
        viewmatrix=torch.eye(4, device="cuda"), projmatrix=projection, sh_degree=3,
        campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=False, antialiasing=False,
    )
    inputs = {name: value.cuda().contiguous().requires_grad_(True) for name, value in case["inputs"].items()}
    image, radii, depth = GaussianRasterizer(settings)(**inputs)
    loss = image.square().mean() + .05 * depth.mean()
    loss.backward()
    assert torch.isfinite(image).all() and torch.isfinite(depth).all() and torch.isfinite(loss)
    assert (radii > 0).any() and (radii[-2:] == 0).all()
    gradients = {}
    for name, value in inputs.items():
        assert value.grad is not None and torch.isfinite(value.grad).all(), name
        gradients[name] = value.grad.detach().cpu()
    assert gradients["means3D"].abs().sum() > 0
    return {"color": image.detach().cpu(), "radii": radii.cpu(), "depth": depth.detach().cpu(),
            "gradients": gradients, "loss": loss.item()}


def sparse_update_case():
    import torch
    from diff_gaussian_rasterization import SparseGaussianAdam
    param = torch.nn.Parameter(torch.arange(12, device="cuda", dtype=torch.float32).reshape(4, 3) / 10)
    optimizer = SparseGaussianAdam([param], lr=.01, eps=1e-8)
    states = []
    for visible in [torch.tensor([True, False, True, False], device="cuda"),
                    torch.tensor([False, True, False, True], device="cuda")]:
        before = param.detach().clone()
        previous = optimizer.state.get(param, {})
        before_m = previous.get("exp_avg", torch.zeros_like(param)).clone()
        before_v = previous.get("exp_avg_sq", torch.zeros_like(param)).clone()
        param.grad = torch.full_like(param, .25)
        optimizer.step(visible, param.shape[0])
        state = optimizer.state[param]
        assert torch.equal(param[~visible], before[~visible])
        assert torch.equal(state["exp_avg"][~visible], before_m[~visible])
        assert torch.equal(state["exp_avg_sq"][~visible], before_v[~visible])
        assert not torch.equal(param[visible], before[visible])
        states.append({"param": param.detach().cpu().clone(), "exp_avg": state["exp_avg"].cpu().clone(),
                       "exp_avg_sq": state["exp_avg_sq"].cpu().clone()})
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="code-02-taming-3dgs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture-reference", type=Path, help="Save the currently installed build's outputs before reinstalling")
    group.add_argument("--reference", type=Path, help="Compare with a pre-rebuild reference")
    parser.add_argument("--output", type=Path, help="Save a JSON report")
    args = parser.parse_args()
    code_root = (REPO / "training" / args.code).resolve()
    if code_root.parent != (REPO / "training").resolve():
        parser.error("--code must be a direct folder under training/.")
    sys.path.insert(0, str(code_root))
    import torch
    from utils.rasterizer_provenance import installed_build_info, SOURCE_ROOT
    if args.capture_reference and args.capture_reference.exists():
        raise FileExistsError(args.capture_reference)
    build = None if args.capture_reference else installed_build_info()
    saved = torch.load(args.reference, map_location="cpu", weights_only=True) if args.reference else None
    cases = saved["cases"] if saved else [input_case(64, 48, 123), input_case(79, 61, 456)]
    capture, report = [], {"build": build, "cases": [], "sparse_adam_mask_checks": True}
    for case in cases:
        actual = render_case(case)
        row = {"width": case["width"], "height": case["height"], "loss": actual["loss"],
               "visible_gaussians": int((actual["radii"] > 0).sum())}
        if saved:
            previous = case["result"]
            for key in ["color", "depth"]:
                torch.testing.assert_close(actual[key], previous[key], atol=2e-6, rtol=2e-5)
                row[key + "_max_abs_difference"] = (actual[key] - previous[key]).abs().max().item()
            assert torch.equal(actual["radii"], previous["radii"])
            for name in actual["gradients"]:
                torch.testing.assert_close(actual["gradients"][name], previous["gradients"][name], atol=3e-5, rtol=3e-4)
            row["gradient_max_abs_difference"] = max(
                (actual["gradients"][name] - previous["gradients"][name]).abs().max().item() for name in actual["gradients"]
            )
        capture.append({**case, "result": actual})
        report["cases"].append(row)
    adam = sparse_update_case()
    if saved:
        for actual, previous in zip(adam, saved["adam"]):
            for name in actual:
                torch.testing.assert_close(actual[name], previous[name], atol=1e-7, rtol=1e-6)
        report["sparse_adam_reference_matches"] = True
    if args.capture_reference:
        args.capture_reference.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cases": capture, "adam": adam}, args.capture_reference)
        print(f"Saved installed rasterizer reference: {args.capture_reference}")
    else:
        report["stale_source_checks"] = []
        with tempfile.TemporaryDirectory(prefix="rasterizer-stale-") as temporary:
            parent = Path(temporary).resolve()
            copied = parent / "source"
            assert copied.is_relative_to(parent)
            shutil.copytree(SOURCE_ROOT, copied)
            inline = next(copied.glob("third_party/glm/glm/detail/*.inl"))
            for path in [copied / "cuda_rasterizer/forward.cu", inline]:
                original = path.read_bytes()
                path.write_bytes(original + b"\n// temporary stale build check\n")
                try:
                    installed_build_info(copied)
                except RuntimeError as error:
                    assert "changed since" in str(error), error
                else:
                    raise AssertionError(f"Changed source accepted: {path}")
                path.write_bytes(original)
                report["stale_source_checks"].append(path.relative_to(copied).as_posix())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "build"}, indent=2))
    if not args.capture_reference:
        print("Rasterizer rendering/gradient/Sparse Adam/provenance checks passed.")


if __name__ == "__main__":
    main()
