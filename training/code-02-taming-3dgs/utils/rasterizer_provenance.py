"""Verify the source and installed CUDA build of this code version's rasterizer."""

import hashlib
import importlib.util
import json
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "extensions/diff-gaussian-rasterization"
SUFFIXES = {".py", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".hxx", ".inl"}
EXCLUDED = {".git", "__pycache__", "build", "dist", "tests", "doc", "images"}


def source_snapshot(source_root=SOURCE_ROOT):
    """Include GLM inline implementations; normalize CRLF for Git checkouts."""
    root = Path(source_root).resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(p in EXCLUDED or p.endswith(".egg-info") for p in relative.parts):
            continue
        if path.is_file() and path.suffix in SUFFIXES:
            files[relative.as_posix()] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    required = {"setup.py", "cuda_rasterizer/forward.cu", "cuda_rasterizer/backward.cu",
                "cuda_rasterizer/adam.cu", "diff_gaussian_rasterization/__init__.py",
                "third_party/glm/glm/glm.hpp", "third_party/glm/glm/detail/setup.hpp"}
    if not required <= files.keys():
        raise RuntimeError(f"Incomplete rasterizer/GLM sources: {root}")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"source_sha256": hashlib.sha256(encoded).hexdigest(), "files_sha256": files,
            "hash_normalization": "CRLF to LF for build/runtime text sources, including GLM .inl"}


def installed_build_info(source_root=SOURCE_ROOT):
    import diff_gaussian_rasterization as rasterizer
    rebuild = "Run tools/build/rebuild-rasterizer.py with the matching Conda Python."
    if not hasattr(rasterizer, "SparseGaussianAdam"):
        raise RuntimeError(f"This code requires the 3dgs_accel rasterizer. {rebuild}")
    package_path = Path(rasterizer.__file__)
    manifest_path = package_path.parent / "_build_info.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Installed rasterizer has no repository build manifest. {rebuild}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != source_snapshot(source_root)["source_sha256"]:
        raise RuntimeError(f"Rasterizer or GLM sources changed since the installed build. {rebuild}")
    native_path = Path(importlib.util.find_spec("diff_gaussian_rasterization._C").origin)
    return {**manifest, "source_path": str(Path(source_root).resolve()), "package_path": str(package_path),
            "binary_path": str(native_path), "binary_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest()}
