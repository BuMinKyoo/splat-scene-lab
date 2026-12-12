"""Build the vendored Fused SSIM with the current Conda Python (Windows)."""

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


def load_provenance(code_root):
    path = code_root / "utils" / "fused_ssim_provenance.py"
    spec = importlib.util.spec_from_file_location("fused_ssim_provenance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compiler_environment(cuda_home, arch):
    env = {key.upper(): value for key, value in os.environ.items()}
    env["VSLANG"] = "1033"
    vswhere = Path(env.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    installation = subprocess.check_output([
        str(vswhere), "-latest", "-version", "[17.0,18.0)", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
    ], text=True).strip()
    dev_cmd = Path(installation) / "Common7/Tools/VsDevCmd.bat"
    if not installation or not dev_cmd.is_file():
        raise RuntimeError("Install Visual Studio 2022 C++ x64 build tools first.")
    # Only read compiler environment variables from CMD; file operations stay in Python.
    result = subprocess.run(
        f'call "{dev_cmd}" -arch=x64 -host_arch=x64 >nul && set',
        shell=True, executable=env.get("COMSPEC", "cmd.exe"), env=env,
        capture_output=True, text=True, errors="replace", check=True,
    )
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            env[key.upper()] = value
    env["CUDA_HOME"] = env["CUDA_PATH"] = str(cuda_home)
    env["PATH"] = str(cuda_home / "bin") + os.pathsep + env["PATH"]
    env["DISTUTILS_USE_SDK"] = "1"
    env["NVCC_PREPEND_FLAGS"] = "--allow-unsupported-compiler"
    env["TORCH_CUDA_ARCH_LIST"] = arch
    env.setdefault("MAX_JOBS", "2")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="code-02-taming-3dgs", help="Folder name under training/")
    parser.add_argument("--cuda-home", type=Path, default=Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"))
    parser.add_argument("--arch", help="CUDA compute capability; defaults to the current GPU")
    parser.add_argument("--build-root", type=Path, default=Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "splat-scene-lab/builds/fused-ssim")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This helper configures the project's Windows/MSVC build environment.")
    code_root = (REPO / "training" / args.code).resolve()
    if code_root.parent != (REPO / "training").resolve():
        parser.error("--code must be a direct folder under training/.")
    cuda_home = args.cuda_home.resolve()
    if not (cuda_home / "bin/nvcc.exe").is_file():
        parser.error(f"CUDA Toolkit nvcc not found: {cuda_home}")
    import torch
    arch = args.arch or ".".join(map(str, torch.cuda.get_device_capability()))
    provenance = load_provenance(code_root)
    source_root = code_root / "extensions/fused-ssim"
    snapshot = provenance.source_snapshot(source_root)
    upstream = json.loads((source_root / "UPSTREAM.json").read_text(encoding="utf-8"))
    build_root = args.build_root.resolve()
    if not str(build_root).isascii():
        parser.error("Use --build-root with an ASCII path (NVCC build paths).")
    build_root.mkdir(parents=True, exist_ok=True)
    env = compiler_environment(cuda_home, arch)
    nvcc_version = subprocess.check_output([str(cuda_home / "bin/nvcc.exe"), "--version"], env=env, text=True).strip()
    print(f"Python: {sys.executable}\nSource: {source_root}\nSHA256: {snapshot['source_sha256']}\n{nvcc_version}", flush=True)
    # Compile a fresh ASCII-path snapshot; the repository remains the authoritative source.
    with tempfile.TemporaryDirectory(prefix="repo-", dir=build_root) as temporary:
        stage = Path(temporary).resolve()
        if not stage.is_relative_to(build_root) or stage == build_root:
            raise RuntimeError("Temporary build path is outside the designated build directory.")
        shutil.copytree(source_root, stage, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "build", "dist", "*.egg-info", "*.pyd", "*.so", "*.obj", "*.o",
        ))
        if provenance.source_snapshot(stage) != snapshot:
            raise RuntimeError("Sources changed while the build snapshot was copied. Retry the build.")
        manifest = {
            "upstream_repository": upstream["repository"], "upstream_commit": upstream["commit"],
            **snapshot, "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "built_from": str(source_root.resolve()), "python": sys.executable,
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cuda_home": str(cuda_home), "nvcc_version": nvcc_version,
            "cuda_arch": arch, "nvcc_prepend_flags": env["NVCC_PREPEND_FLAGS"],
        }
        (stage / "fused_ssim/_build_info.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        subprocess.run([
            sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
            "--no-index", "--force-reinstall", "--no-cache-dir", str(stage),
        ], cwd=stage, env=env, check=True)
        if provenance.source_snapshot(source_root) != snapshot:
            raise RuntimeError("Repository sources changed during compilation. Rebuild again before training.")
    # Inspect in a fresh interpreter: an already loaded .pyd cannot be refreshed in place.
    subprocess.run([
        sys.executable, "-B", "-c",
        "import sys,json; sys.path.insert(0,sys.argv[1]); "
        "from utils.fused_ssim_provenance import installed_build_info; "
        "print(json.dumps(installed_build_info(),indent=2))",
        str(code_root),
    ], cwd=REPO, env=env, check=True)
    print("Fused SSIM rebuilt from repository sources. Restart running notebook kernels before use.")


if __name__ == "__main__":
    main()
