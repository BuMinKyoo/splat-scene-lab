"""Check repository Fused SSIM provenance, CUDA values, and image gradients."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import shutil


REPO = Path(__file__).resolve().parents[2]


def reference_ssim(a, b, padding):
    import torch
    import torch.nn.functional as F
    weights = torch.exp(-torch.arange(-5, 6, device=a.device, dtype=a.dtype).square() / (2 * 1.5**2))
    weights /= weights.sum()
    window = (weights[:, None] * weights[None, :]).expand(a.shape[1], 1, 11, 11).contiguous()

    def blur(value):
        return F.conv2d(value, window, padding=5, groups=a.shape[1])

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a.square(), blur(b * b) - mu_b.square()
    covariance = blur(a * b) - mu_a * mu_b
    result = ((2 * mu_a * mu_b + .01**2) * (2 * covariance + .03**2)) / (
        (mu_a.square() + mu_b.square() + .01**2) * (var_a + var_b + .03**2)
    )
    if padding == "valid":
        result = result[:, :, 5:-5, 5:-5]
    return result.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="code-02-taming-3dgs")
    parser.add_argument("--reference", type=Path, help="Optional migration reference saved before rebuilding")
    parser.add_argument("--output", type=Path, help="Optional JSON result path")
    args = parser.parse_args()
    code_root = (REPO / "training" / args.code).resolve()
    if code_root.parent != (REPO / "training").resolve():
        parser.error("--code must be a direct folder under training/.")
    sys.path.insert(0, str(code_root))
    from utils.fused_ssim_provenance import installed_build_info, SOURCE_ROOT
    import torch
    from fused_ssim import fused_ssim
    torch.backends.cudnn.allow_tf32 = False
    report = {"build": installed_build_info(), "cases": [], "migration": []}
    generator = torch.Generator(device="cuda").manual_seed(123)
    cases = [((1, 3, 32, 40), "same", False), ((2, 3, 17, 19), "same", False),
             ((1, 3, 32, 40), "valid", False), ((1, 3, 16, 16), "same", True)]
    for shape, padding, identical in cases:
        a = torch.rand(shape, generator=generator, device="cuda", requires_grad=True)
        b = a.detach().clone() if identical else torch.rand(shape, generator=generator, device="cuda")
        reference_input = a.detach().clone().requires_grad_(True)
        actual = fused_ssim(a, b, padding=padding)
        expected = reference_ssim(reference_input, b, padding)
        actual.backward()
        expected.backward()
        assert torch.isfinite(actual) and torch.isfinite(a.grad).all()
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(a.grad, reference_input.grad, atol=2e-6, rtol=2e-4)
        report["cases"].append({
            "shape": shape, "padding": padding, "identical": identical,
            "ssim": actual.item(), "value_abs_error": abs(actual.item() - expected.item()),
            "gradient_max_abs_error": (a.grad - reference_input.grad).abs().max().item(),
        })
    if args.reference:
        for saved in torch.load(args.reference, map_location="cpu", weights_only=True):
            a = saved["a"].cuda().requires_grad_(True)
            value = fused_ssim(a, saved["b"].cuda(), padding=saved["padding"])
            value.backward()
            torch.testing.assert_close(value.cpu(), saved["value"], atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(a.grad.cpu(), saved["grad"], atol=1e-7, rtol=1e-6)
            report["migration"].append({
                "value_abs_difference": abs(value.item() - saved["value"].item()),
                "gradient_max_abs_difference": (a.grad.cpu() - saved["grad"]).abs().max().item(),
            })
    # Mutate a temporary source copy; never change the repository's real CUDA source.
    with tempfile.TemporaryDirectory(prefix="fused-ssim-stale-") as temporary:
        copied = Path(temporary).resolve() / "source"
        assert copied.is_relative_to(Path(temporary).resolve())
        shutil.copytree(SOURCE_ROOT, copied)
        with (copied / "ssim.cu").open("a", encoding="utf-8") as output:
            output.write("\n// stale-build detection check\n")
        try:
            installed_build_info(copied)
        except RuntimeError as error:
            assert "changed since" in str(error)
            report["stale_build_rejected"] = True
        else:
            raise AssertionError("Changed CUDA source was accepted without rebuilding")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Fused SSIM CUDA value/gradient/provenance checks passed.")


if __name__ == "__main__":
    main()
