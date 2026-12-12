"""Evaluate saved PLYs with a shared LPIPS metric and two renderer environments."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time


REPO = Path(__file__).resolve().parents[2]
RENDERERS = {"standard": "code-01-baseline", "accelerated": "code-02-taming-3dgs"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values):
    import numpy as np
    array = np.asarray(values, dtype=float)
    if not len(array) or not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError("Render timings must be finite and positive")
    return {"mean_ms": float(array.mean()), "median_ms": float(np.median(array)),
            "p95_ms": float(np.percentile(array, 95)), "fps": 1000.0 / float(array.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--iteration", type=int, help="Defaults to the latest saved PLY")
    parser.add_argument("--renderer", choices=RENDERERS, required=True)
    parser.add_argument("--quality", action="store_true", help="Compute common LPIPS using the standard renderer")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up frames per camera")
    parser.add_argument("--repeats", type=int, default=30, help="Measured frames per camera per round")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.rounds) < 1:
        parser.error("warmup, repeats and rounds must be positive")
    if args.quality and args.renderer != "standard":
        parser.error("Use the common standard renderer for LPIPS")
    code_root = REPO / "training" / RENDERERS[args.renderer]
    sys.path.insert(0, str(code_root))
    import numpy as np
    import torch
    from arguments import ModelParams, PipelineParams
    from gaussian_renderer import render
    from scene import Scene, GaussianModel
    import diff_gaussian_rasterization as rasterizer
    accelerated = hasattr(rasterizer, "SparseGaussianAdam")
    if accelerated != (args.renderer == "accelerated"):
        raise RuntimeError("Wrong rasterizer environment. Select the matching Conda Python.")
    rasterizer_build = None
    if accelerated:
        from utils.rasterizer_provenance import installed_build_info
        rasterizer_build = installed_build_info()
    run = args.model_path.resolve()
    info_path = run / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    choices = [int(p.name.removeprefix("iteration_")) for p in (run / "point_cloud").glob("iteration_*")
               if p.name.removeprefix("iteration_").isdigit() and (p / "point_cloud.ply").is_file()]
    iteration = args.iteration if args.iteration is not None else max(choices)
    ply = run / f"point_cloud/iteration_{iteration}/point_cloud.ply"
    ply_hash = sha256(ply)
    # ModelParams supplies defaults for old metadata; never evaluate cfg_args as Python code.
    settings_parser = argparse.ArgumentParser()
    model_params = ModelParams(settings_parser)
    pipeline_params = PipelineParams(settings_parser)
    defaults = settings_parser.parse_args([])
    dataset = model_params.extract(defaults)
    pipeline = pipeline_params.extract(defaults)
    for key, value in info["model"].items():
        if hasattr(dataset, key):
            setattr(dataset, key, value)
    for key, value in info.get("pipeline", {}).items():
        if hasattr(pipeline, key):
            setattr(pipeline, key, value)
    dataset.model_path, dataset.data_device = str(run), "cpu"
    if not dataset.eval:
        raise ValueError("This evaluation requires a held-out test split (--eval training)")
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        views = scene.getTestCameras()
        if not views:
            raise ValueError("No held-out cameras found")
        signature = hashlib.sha256()
        view_info = []
        for view in views:
            signature.update(view.image_name.encode("utf-8"))
            for tensor in [view.world_view_transform, view.full_proj_transform, view.original_image]:
                signature.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            view_info.append({"name": view.image_name, "width": view.image_width, "height": view.image_height})
        model = {"code_version": info["code_version"], "iteration": iteration, "ply_sha256": ply_hash,
                 "gaussian_count": len(gaussians.get_xyz), "ply_bytes": ply.stat().st_size}
        protocol = {"camera_image_sha256": signature.hexdigest(), "views": view_info,
                    "warmup_per_view": args.warmup, "repeats_per_view_per_round": args.repeats,
                    "rounds": args.rounds, "timing_scope": "render function, synchronized wall time; no disk IO or display",
                    "use_trained_exp": dataset.train_test_exp, "pipeline": vars(pipeline), "tf32": False}
        output = run / "evaluation-benchmark.json"
        result = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {
            "schema_version": 1, "model": model, "protocol": protocol, "quality": None, "rendering": {},
        }
        if result.get("schema_version") != 1 or result["model"] != model or result["protocol"] != protocol:
            raise ValueError("Existing evaluation uses a different model/protocol. Preserve it before starting another evaluation.")
        if args.renderer in result["rendering"]:
            raise ValueError(f"{args.renderer} was already measured; preserve the previous JSON before repeating")
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")

        def draw(view):
            return render(view, gaussians, pipeline, background, separate_sh=accelerated,
                          use_trained_exp=dataset.train_test_exp)["render"]

        for view in views:
            for _ in range(args.warmup):
                image = draw(view)
        del image
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples = []
        for round_index in range(args.rounds):
            # Rotate camera order between rounds, identically for both renderers.
            ordered = views[round_index % len(views):] + views[:round_index % len(views)]
            for view in ordered:
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    wall_start = time.perf_counter()
                    start.record()
                    image = draw(view)
                    end.record()
                    end.synchronize()
                    wall_ms = (time.perf_counter() - wall_start) * 1000
                    samples.append({"round": round_index + 1, "view": view.image_name,
                                    "wall_ms": wall_ms, "gpu_ms": start.elapsed_time(end)})
                    del image
            print(f"{args.renderer}: round {round_index + 1}/{args.rounds} completed", flush=True)
        native_path = Path(importlib.util.find_spec("diff_gaussian_rasterization._C").origin)
        method = json.loads((code_root / "method.json").read_text(encoding="utf-8"))
        result["rendering"][args.renderer] = {
            "wall": summary([s["wall_ms"] for s in samples]), "gpu": summary([s["gpu_ms"] for s in samples]),
            "rounds": [{"round": r, **summary([s["wall_ms"] for s in samples if s["round"] == r])}
                       for r in range(1, args.rounds + 1)],
            "samples": samples, "sample_count": len(samples),
            "environment": {"python": sys.executable, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(0), "renderer_code": RENDERERS[args.renderer],
                            "rasterizer_commit": method["rasterizer_commit"], "binary_sha256": sha256(native_path),
                            "rasterizer_build": rasterizer_build,
                            "renderer_source_sha256": sha256(code_root / "gaussian_renderer/__init__.py"),
                            "benchmark_source_sha256": sha256(__file__)},
        }
        # LPIPS is evaluated after timing; its network is never resident during render measurements.
        if args.quality:
            import lpips
            from utils.image_utils import psnr
            from utils.loss_utils import l1_loss, ssim
            metric = lpips.LPIPS(net="vgg", version="0.1", verbose=False).cuda().eval()
            probe = torch.rand(1, 3, 32, 32, device="cuda")
            identity = metric(probe, probe, normalize=True).item()
            different = metric(probe, 1 - probe, normalize=True).item()
            if abs(identity) > 1e-6 or not np.isfinite(different) or different <= 0:
                raise AssertionError("LPIPS identity/different-image sanity check failed")
            per_view = []
            for view in views:
                image, gt = draw(view).clamp(0, 1), view.original_image[:3].cuda().clamp(0, 1)
                if dataset.train_test_exp:
                    image, gt = image[..., image.shape[-1] // 2:], gt[..., gt.shape[-1] // 2:]
                row = {"view": view.image_name, "lpips": metric(image[None], gt[None], normalize=True).item(),
                       "psnr": psnr(image, gt).mean().item(), "l1": l1_loss(image, gt).item(), "ssim": ssim(image, gt).item()}
                if not np.isfinite([row[k] for k in ["lpips", "psnr", "l1", "ssim"]]).all():
                    raise ValueError("Non-finite image quality metric")
                per_view.append(row)
            weights = Path(lpips.__file__).parent / "weights/v0.1/vgg.pth"
            vgg_weights = Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth"
            result["quality"] = {
                "renderer": "standard", "network": "vgg", "metric_version": "0.1",
                "package_version": importlib.metadata.version("lpips"), "normalization": "RGB [0,1] to [-1,1] via normalize=True",
                "lpips_weights_sha256": sha256(weights), "vgg_weights_sha256": sha256(vgg_weights),
                "identity_lpips": identity, "different_image_lpips": different,
                "mean_lpips": float(np.mean([v["lpips"] for v in per_view])), "per_view": per_view,
            }
        if sha256(ply) != ply_hash:
            raise RuntimeError("PLY changed while measuring")
        result["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(output)
        wall = result["rendering"][args.renderer]["wall"]
        print(json.dumps({"output": str(output), "renderer": args.renderer, **wall,
                          "lpips": (result["quality"] or {}).get("mean_lpips")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
