"""Read saved PLY evaluations and display them in all comparison notebooks."""

import json
import math
from pathlib import Path


def load_evaluation(folder, info=None):
    path = Path(folder) / "evaluation-benchmark.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if value.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported evaluation schema")
    if info and value["model"]["code_version"] != info.get("code_version"):
        raise ValueError(f"{path}: evaluation belongs to another code version")
    quality = value.get("quality")
    if quality:
        scores = [v["lpips"] for v in quality["per_view"]]
        if not scores or not all(math.isfinite(x) and x >= 0 for x in scores):
            raise ValueError(f"{path}: invalid LPIPS scores")
        if not math.isclose(quality["mean_lpips"], sum(scores) / len(scores), abs_tol=1e-6):
            raise ValueError(f"{path}: LPIPS mean does not match per-view values")
    for renderer in value.get("rendering", {}).values():
        wall = renderer["wall"]
        if not all(math.isfinite(wall[key]) and wall[key] > 0 for key in ["fps", "mean_ms", "median_ms", "p95_ms"]):
            raise ValueError(f"{path}: invalid render timing")
        if not math.isclose(wall["fps"] * wall["mean_ms"], 1000, rel_tol=1e-6):
            raise ValueError(f"{path}: FPS and frame time are inconsistent")
        if len(renderer["samples"]) != renderer["sample_count"]:
            raise ValueError(f"{path}: render sample count mismatch")
    return value


def comparison_issues(runs):
    issues = []
    present = [r["ply_evaluation"] for r in runs if r.get("ply_evaluation")]
    for other in present[1:]:
        if other["protocol"] != present[0]["protocol"]:
            issues.append("Evaluation cameras/images or timing protocol differ")
            break
    qualities = [v["quality"] for v in present if v.get("quality")]
    for key in ["renderer", "network", "metric_version", "normalization", "lpips_weights_sha256", "vgg_weights_sha256"]:
        if any(q.get(key) != qualities[0].get(key) for q in qualities[1:]):
            issues.append(f"LPIPS {key} differs")
    for name in ["standard", "accelerated"]:
        environments = [v["rendering"][name]["environment"] for v in present if name in v["rendering"]]
        for key in ["gpu", "torch", "torch_cuda", "binary_sha256", "renderer_source_sha256", "benchmark_source_sha256"]:
            if any(e.get(key) != environments[0].get(key) for e in environments[1:]):
                issues.append(f"{name}: {key} differs")
    return issues


def show_evaluation_report(runs):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    from IPython.display import Markdown, display

    def text(value, places=4):
        return "미측정" if value is None else f"{value:.{places}f}"

    def metric(run, renderer, key):
        evaluation = run.get("ply_evaluation") or {}
        return evaluation.get("rendering", {}).get(renderer, {}).get("wall", {}).get(key)

    rows = []
    for run in runs:
        evaluation = run.get("ply_evaluation") or {}
        quality = evaluation.get("quality") or {}
        model = evaluation.get("model") or {}
        rows.append([run["label"], model.get("code_version", "미측정"), str(model.get("iteration", "—")),
                     text(quality.get("mean_lpips")), text(metric(run, "standard", "fps"), 2),
                     text(metric(run, "accelerated", "fps"), 2), text(metric(run, "standard", "p95_ms"), 3),
                     text(metric(run, "accelerated", "p95_ms"), 3)])
    headers = ["Result", "PLY code", "PLY iteration", "LPIPS ↓", "Standard FPS ↑", "Accelerated FPS ↑",
               "Standard P95 ms ↓", "Accelerated P95 ms ↓"]
    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    table.extend("| " + " | ".join(row) + " |" for row in rows)
    display(Markdown("\n".join(table)))
    present = [run for run in runs if run.get("ply_evaluation")]
    if not present:
        display(Markdown("PLY 평가 결과가 없습니다. 각 결과 폴더의 `evaluation-benchmark.json`을 준비하세요."))
        return {"measured": 0, "issues": [], "differences": []}
    issues = comparison_issues(runs)
    if issues:
        display(Markdown("**비교 조건 차이 — 차이 표를 생략합니다:** " + "; ".join(issues)))
    display(Markdown(
        "LPIPS는 공통 표준 렌더러의 평가 시점 평균입니다. FPS는 CPU 호출과 GPU 완료를 포함한 **렌더 함수 기준**이며 "
        "파일 로딩·이미지 저장·화면 표시는 제외합니다. P95는 측정 프레임 시간의 95백분위수입니다."
    ))
    metadata = []
    for run in present:
        value = run["ply_evaluation"]
        sizes = sorted({f"{v['width']}×{v['height']}" for v in value["protocol"]["views"]})
        metadata.append(f"{run['label']}: {len(value['protocol']['views'])} views / {', '.join(sizes)} / "
                        f"{value['protocol']['rounds']} rounds")
    display(Markdown(" · ".join(metadata)))
    labels, colors = [r["label"] for r in runs], [r["color"] for r in runs]
    x = np.arange(len(runs))
    width = min(18, max(8, len(runs) * 1.25))
    scores = [(r.get("ply_evaluation") or {}).get("quality") or {} for r in runs]
    if any("mean_lpips" in q for q in scores):
        fig, ax = plt.subplots(figsize=(width, 3.8), layout="constrained")
        ax.bar(x, [q.get("mean_lpips", np.nan) for q in scores], color=colors)
        ax.set(title="Held-out LPIPS (common standard renderer)", ylabel="LPIPS (lower is better)")
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=.25)
        plt.show()
    for key, title, ylabel in [("fps", "Render function throughput", "Frames / second"),
                               ("p95_ms", "Render function P95 frame time", "Milliseconds (lower is better)")]:
        if not any(metric(run, renderer, key) is not None for run in runs for renderer in ["standard", "accelerated"]):
            continue
        fig, ax = plt.subplots(figsize=(width, 3.8), layout="constrained")
        for offset, renderer, hatch in [(-.18, "standard", ""), (.18, "accelerated", "//")]:
            values = [metric(run, renderer, key) for run in runs]
            ax.bar(x + offset, [v if v is not None else np.nan for v in values], width=.34, color=colors,
                   hatch=hatch, alpha=.8 if hatch else 1)
        ax.set(title=title, ylabel=ylabel)
        ax.set_xticks(x, labels)
        ax.legend(handles=[Patch(facecolor="gray", label="Standard"), Patch(facecolor="gray", hatch="//", label="Accelerated")])
        ax.grid(axis="y", alpha=.25)
        plt.show()
    photo_names = list(dict.fromkeys(v["view"] for q in scores for v in q.get("per_view", [])))
    if photo_names:
        fig, ax = plt.subplots(figsize=(width, 4.2), layout="constrained")
        for run, quality in zip(runs, scores):
            by_name = {v["view"]: v["lpips"] for v in quality.get("per_view", [])}
            if by_name:
                ax.plot(range(len(photo_names)), [by_name.get(name, np.nan) for name in photo_names], color=run["color"],
                        marker=run["marker"], linestyle=run["linestyle"], label=run["label"])
        ax.set(title="LPIPS by held-out view", ylabel="LPIPS (lower is better)")
        ax.set_xticks(range(len(photo_names)), [str(i + 1) for i in range(len(photo_names))])
        ax.set_xlabel("Held-out view index (file names listed below)")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        plt.show()
        display(Markdown("\n".join(f"- {i + 1}: `{name}`" for i, name in enumerate(photo_names))))
    differences = []
    if not issues and len(runs) > 1:
        reference_quality = scores[0].get("mean_lpips")
        for run, quality in zip(runs[1:], scores[1:]):
            row = {"result": run["label"], "lpips_delta": None, "standard_fps_ratio": None, "accelerated_fps_ratio": None}
            if reference_quality is not None and quality.get("mean_lpips") is not None:
                row["lpips_delta"] = quality["mean_lpips"] - reference_quality
            for renderer in ["standard", "accelerated"]:
                base, target = metric(runs[0], renderer, "fps"), metric(run, renderer, "fps")
                if base is not None and target is not None:
                    row[f"{renderer}_fps_ratio"] = target / base
            differences.append(row)
        lines = ["| Compared | Δ LPIPS (target − reference) | Standard FPS ratio | Accelerated FPS ratio |",
                 "| --- | --- | --- | --- |"]
        lines.extend(f"| {r['result']} | {text(r['lpips_delta'])} | {text(r['standard_fps_ratio'])} | {text(r['accelerated_fps_ratio'])} |"
                     for r in differences)
        display(Markdown("\n".join(lines)))
    return {"measured": len(present), "issues": issues, "differences": differences}
