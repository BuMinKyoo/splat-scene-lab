"""Identify the repository sources and the installed Fused SSIM CUDA build."""

import hashlib
import importlib.util
import json
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "extensions" / "fused-ssim"
SOURCE_SUFFIXES = {".py", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp"}
EXCLUDED_DIRS = {".git", "build", "dist", "__pycache__", "tests", "images"}


def source_snapshot(source_root=SOURCE_ROOT):
    """Hash build/runtime sources; exclude examples and generated artifacts."""
    root = Path(source_root).resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_file() and path.suffix in SOURCE_SUFFIXES:
            files[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not {"setup.py", "ssim.cu", "ssim.h", "ext.cpp", "fused_ssim/__init__.py"} <= files.keys():
        raise RuntimeError(f"Incomplete Fused SSIM source tree: {root}")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"source_sha256": hashlib.sha256(encoded).hexdigest(), "files_sha256": files}


def installed_build_info(source_root=SOURCE_ROOT):
    """Reject a stale/unmanaged build before training writes its output files."""
    package = importlib.util.find_spec("fused_ssim")
    native = importlib.util.find_spec("fused_ssim_cuda")
    rebuild = "Run tools/build/rebuild-fused-ssim.py with this code version's Conda Python."
    if package is None or native is None:
        raise RuntimeError(f"Fused SSIM is not installed. {rebuild}")
    manifest_path = Path(package.origin).parent / "_build_info.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Installed Fused SSIM has no repository build manifest. {rebuild}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = source_snapshot(source_root)
    if manifest.get("source_sha256") != snapshot["source_sha256"]:
        raise RuntimeError(f"Fused SSIM sources changed since the installed build. {rebuild}")
    native_path = Path(native.origin)
    return {
        **manifest,
        "source_path": str(Path(source_root).resolve()),
        "package_path": package.origin,
        "binary_path": str(native_path),
        "binary_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
    }
