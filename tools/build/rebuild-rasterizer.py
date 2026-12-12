"""Rebuild the vendored 3dgs_accel and GLM sources with the current Conda Python."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[2]


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="code-02-taming-3dgs")
    parser.add_argument("--cuda-home", type=Path, default=Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"))
    parser.add_argument("--arch", help="Defaults to the current GPU's compute capability")
    parser.add_argument("--build-root", type=Path, default=Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "splat-scene-lab/builds/rasterizer")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This helper configures Windows, CUDA 12.4 and Visual Studio 2022.")
    code_root = (REPO / "training" / args.code).resolve()
    if code_root.parent != (REPO / "training").resolve():
        parser.error("--code must be a direct folder under training/.")
    cuda_home = args.cuda_home.resolve()
    if not (cuda_home / "bin/nvcc.exe").is_file():
        parser.error(f"CUDA Toolkit not found: {cuda_home}")
    import torch
    arch = args.arch or ".".join(map(str, torch.cuda.get_device_capability()))
    provenance = module_from_file("rasterizer_provenance", code_root / "utils/rasterizer_provenance.py")
    compiler = module_from_file("fused_ssim_builder", REPO / "tools/build/rebuild-fused-ssim.py")
    source = code_root / "extensions/diff-gaussian-rasterization"
    snapshot = provenance.source_snapshot(source)
    upstream = json.loads((source / "UPSTREAM.json").read_text(encoding="utf-8"))
    glm = json.loads((source / "third_party/glm/UPSTREAM.json").read_text(encoding="utf-8"))
    env = compiler.compiler_environment(cuda_home, arch)
    build_root = args.build_root.resolve()
    if not str(build_root).isascii():
        parser.error("Use --build-root with an ASCII path.")
    build_root.mkdir(parents=True, exist_ok=True)
    nvcc = subprocess.check_output([str(cuda_home / "bin/nvcc.exe"), "--version"], env=env, text=True).strip()
    print(f"Python: {sys.executable}\nSource: {source}\nSource SHA256: {snapshot['source_sha256']}\n{nvcc}", flush=True)
    with tempfile.TemporaryDirectory(prefix="repo-", dir=build_root) as temporary:
        stage = Path(temporary).resolve()
        if stage == build_root or not stage.is_relative_to(build_root):
            raise RuntimeError("Build snapshot is outside the designated build directory")
        shutil.copytree(source, stage, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "build", "dist", "*.egg-info", "*.pyd", "*.so", "*.obj", "*.o",
        ))
        if provenance.source_snapshot(stage) != snapshot:
            raise RuntimeError("Sources changed while copying. Retry the build.")
        manifest = {**snapshot, "upstream_repository": upstream["repository"], "upstream_commit": upstream["commit"],
                    "upstream_branch": upstream["branch"], "glm_repository": glm["repository"], "glm_commit": glm["commit"],
                    "built_from": str(source.resolve()), "built_at_utc": datetime.now(timezone.utc).isoformat(),
                    "python": sys.executable, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                    "cuda_home": str(cuda_home), "nvcc_version": nvcc, "cuda_arch": arch,
                    "visual_studio_version": env.get("VISUALSTUDIOVERSION"), "msvc_tools_version": env.get("VCTOOLSVERSION"),
                    "nvcc_prepend_flags": env["NVCC_PREPEND_FLAGS"]}
        (stage / "diff_gaussian_rasterization/_build_info.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "--no-index",
                        "--force-reinstall", "--no-cache-dir", str(stage)], cwd=stage, env=env, check=True)
        if provenance.source_snapshot(source) != snapshot:
            raise RuntimeError("Sources changed during compilation; rebuild again before use")
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys,json;sys.path.insert(0,sys.argv[1]);from utils.rasterizer_provenance import installed_build_info;"
                    "v=installed_build_info();print(json.dumps({k:v[k] for k in ['built_from','source_sha256','binary_sha256','glm_commit','cuda_home']}))",
                    str(code_root)], cwd=REPO, env=env, check=True)
    print("Rasterizer rebuilt from repository sources. Start a new training process or notebook kernel.")


if __name__ == "__main__":
    main()
