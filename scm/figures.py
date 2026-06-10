from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


ACCURACY_MODES = ("dense", "sparse_top1")
ROUTING_METRICS = ("mi_bits", "effective_modules", "module_entropy")
DEFAULT_FORMATS = ("png", "pdf", "svg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create the Figure-4-style training evolution plot from standalone "
            "SCM run directories."
        )
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Run directories containing results.json.",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional labels, one per run directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for figure outputs. Defaults to <first-run>/figures.",
    )
    parser.add_argument(
        "--layer",
        default=None,
        help="Routed layer to plot. Defaults to the first routed layer in results.json.",
    )
    parser.add_argument(
        "--routing-mode",
        choices=ACCURACY_MODES,
        default="sparse_top1",
        help="Eval mode used for MI and effective-module panels.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=list(DEFAULT_FORMATS),
        help="Figure formats to write.",
    )
    parser.add_argument(
        "--name",
        default="figure4_training_evolution",
        help="Base filename for the figure and CSV.",
    )
    return parser


def load_json(path: Path) -> Dict[str, object]:
    with path.open("r") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def as_float(value: object) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def as_int(value: object) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def default_label(payload: Dict[str, object], run_dir: Path) -> str:
    args = payload.get("args", {})
    if isinstance(args, dict):
        if args.get("dense_training"):
            return "Dense-trained SCM"
        return "Top-1-trained SCM"
    return run_dir.name


def infer_layer(payload: Dict[str, object], requested_layer: Optional[str]) -> str:
    if requested_layer:
        return requested_layer
    args = payload.get("args", {})
    if isinstance(args, dict):
        routing_layers = args.get("routing_layers")
        if isinstance(routing_layers, list) and routing_layers:
            return str(routing_layers[0])
        if isinstance(routing_layers, str):
            return routing_layers
    routing_stats = payload.get("routing_stats", {})
    if isinstance(routing_stats, dict):
        for name, stats in routing_stats.items():
            if isinstance(stats, dict) and stats.get("active"):
                return str(name)
    return "fc2"


def num_modules(payload: Dict[str, object], layer: str) -> Optional[int]:
    args = payload.get("args", {})
    if isinstance(args, dict):
        value = as_int(args.get("num_modules"))
        if value is not None:
            return value
    routing_stats = payload.get("routing_stats", {})
    if isinstance(routing_stats, dict):
        stats = routing_stats.get(layer)
        if isinstance(stats, dict):
            value = as_int(stats.get("num_modules"))
            if value is not None:
                return value
    return None


def is_dense_training(payload: Dict[str, object]) -> bool:
    args = payload.get("args", {})
    return bool(args.get("dense_training")) if isinstance(args, dict) else False


def first_layer_metrics(
    routing_eval: object,
    mode: str,
    layer: str,
) -> Optional[Dict[str, object]]:
    if not isinstance(routing_eval, dict):
        return None
    by_layer = routing_eval.get(mode)
    if not isinstance(by_layer, dict):
        return None
    metrics = by_layer.get(layer)
    if isinstance(metrics, dict):
        return metrics
    for fallback in by_layer.values():
        if isinstance(fallback, dict):
            return fallback
    return None


def unique_label(label: str, used: Dict[str, int]) -> str:
    count = used.get(label, 0)
    used[label] = count + 1
    if count == 0:
        return label
    return f"{label} #{count + 1}"


def extract_run(
    run_dir: Path,
    label: str,
    layer: str,
    routing_mode: str,
) -> Dict[str, object]:
    payload = load_json(run_dir / "results.json")
    history = payload.get("history", [])
    if not isinstance(history, list):
        history = []

    series: Dict[str, object] = {
        "label": label,
        "run_dir": str(run_dir),
        "layer": layer,
        "num_modules": num_modules(payload, layer),
        "dense_training": is_dense_training(payload),
        "losses": {
            "ce_loss": [],
            "routing_loss": [],
            "weighted_routing_loss": [],
            "loss": [],
        },
        "accuracy": {mode: [] for mode in ACCURACY_MODES},
        "routing": {mode: {metric: [] for metric in ROUTING_METRICS} for mode in ACCURACY_MODES},
        "csv_rows": [],
    }

    csv_rows: List[Dict[str, object]] = []
    for index, row in enumerate(history, start=1):
        if not isinstance(row, dict):
            continue
        epoch = as_int(row.get("epoch")) or index

        losses = series["losses"]
        assert isinstance(losses, dict)
        for metric in losses:
            value = as_float(row.get(metric))
            if value is not None:
                losses[metric].append((epoch, value))

        accuracy = row.get("accuracy", {})
        if isinstance(accuracy, dict):
            for mode in ACCURACY_MODES:
                value = as_float(accuracy.get(mode))
                if value is not None:
                    series_accuracy = series["accuracy"]
                    assert isinstance(series_accuracy, dict)
                    series_accuracy[mode].append((epoch, value))

        routing_eval = row.get("routing_eval", {})
        for mode in ACCURACY_MODES:
            metrics = first_layer_metrics(routing_eval, mode, layer)
            if not metrics:
                continue
            routing = series["routing"]
            assert isinstance(routing, dict)
            mode_routing = routing[mode]
            for metric in ROUTING_METRICS:
                value = as_float(metrics.get(metric))
                if value is not None:
                    mode_routing[metric].append((epoch, value))

        for mode in ACCURACY_MODES:
            routing_metrics = first_layer_metrics(row.get("routing_eval", {}), mode, layer) or {}
            acc_value = None
            if isinstance(accuracy, dict):
                acc_value = as_float(accuracy.get(mode))
            csv_rows.append(
                {
                    "run_label": label,
                    "run_dir": str(run_dir),
                    "epoch": epoch,
                    "mode": mode,
                    "layer": layer,
                    "accuracy": acc_value,
                    "mi_bits": as_float(routing_metrics.get("mi_bits")),
                    "effective_modules": as_float(routing_metrics.get("effective_modules")),
                    "module_entropy": as_float(routing_metrics.get("module_entropy")),
                    "ce_loss": as_float(row.get("ce_loss")),
                    "routing_loss": as_float(row.get("routing_loss")),
                    "weighted_routing_loss": as_float(row.get("weighted_routing_loss")),
                    "total_loss": as_float(row.get("loss")),
                }
            )

    series["csv_rows"] = csv_rows
    if not has_points(series, routing_mode):
        fallback = first_available_routing_mode(series)
        if fallback:
            series["routing_mode"] = fallback
        else:
            series["routing_mode"] = routing_mode
    else:
        series["routing_mode"] = routing_mode
    return series


def has_points(series: Dict[str, object], mode: str) -> bool:
    routing = series.get("routing")
    if not isinstance(routing, dict):
        return False
    by_metric = routing.get(mode)
    if not isinstance(by_metric, dict):
        return False
    return any(bool(by_metric.get(metric)) for metric in ROUTING_METRICS)


def first_available_routing_mode(series: Dict[str, object]) -> Optional[str]:
    for mode in ACCURACY_MODES:
        if has_points(series, mode):
            return mode
    return None


def get_points(
    series: Dict[str, object],
    group: str,
    metric: str,
    mode: Optional[str] = None,
) -> List[Tuple[int, float]]:
    container = series.get(group)
    if not isinstance(container, dict):
        return []
    if mode is None:
        points = container.get(metric)
        return list(points) if isinstance(points, list) else []
    mode_container = container.get(mode)
    if isinstance(mode_container, list):
        return list(mode_container)
    if not isinstance(mode_container, dict):
        return []
    points = mode_container.get(metric)
    return list(points) if isinstance(points, list) else []


def point_values(points: Iterable[Tuple[int, float]]) -> List[float]:
    return [value for _epoch, value in points]


def all_values(
    runs: Sequence[Dict[str, object]],
    group: str,
    metric: str,
    modes: Sequence[str] = ACCURACY_MODES,
) -> List[float]:
    values: List[float] = []
    for series in runs:
        for mode in modes:
            values.extend(point_values(get_points(series, group, metric, mode)))
    return values


def set_metric_ylim(ax, values: Sequence[float], *, floor: float, ceiling: Optional[float] = None) -> None:
    if not values:
        ax.set_ylim(floor, ceiling if ceiling is not None else 1.0)
        return
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        pad = max(abs(hi) * 0.05, 0.02)
    else:
        pad = (hi - lo) * 0.12
    lower = max(floor, lo - pad)
    upper = hi + pad
    if ceiling is not None:
        upper = min(ceiling, max(upper, lower + 0.05))
    ax.set_ylim(lower, upper)


def apply_axis_style(ax) -> None:
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.grid(True, axis="x", color="#f3f4f6", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")
    ax.tick_params(colors="#374151", labelsize=9)


def line_style(series: Dict[str, object], mode: str) -> Tuple[str, str, float]:
    dense_training = bool(series.get("dense_training"))
    if dense_training:
        if mode == "dense":
            return "#2563eb", "-", 2.1
        return "#60a5fa", (0, (4, 3)), 1.8
    if mode == "sparse_top1":
        return "#d97706", "-", 2.1
    return "#f59e0b", (0, (4, 3)), 1.8


def routing_color(series: Dict[str, object]) -> str:
    return "#2563eb" if bool(series.get("dense_training")) else "#d97706"


def mode_label(mode: str) -> str:
    if mode == "dense":
        return "dense eval"
    if mode == "sparse_top1":
        return "sparse top-1 eval"
    return mode


def no_data(ax, message: str) -> None:
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color="#6b7280",
        fontsize=10,
    )


def plot_accuracy(ax, runs: Sequence[Dict[str, object]]) -> None:
    plotted = False
    for series in runs:
        label = str(series["label"])
        accuracy = series.get("accuracy", {})
        if not isinstance(accuracy, dict):
            continue
        for mode in ACCURACY_MODES:
            points = accuracy.get(mode)
            if not points:
                continue
            color, linestyle, linewidth = line_style(series, mode)
            epochs = [epoch for epoch, _value in points]
            values = [value for _epoch, value in points]
            ax.plot(
                epochs,
                values,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                marker="o",
                markersize=3.5,
                label=f"{label}, {mode_label(mode)}",
            )
            plotted = True
    if not plotted:
        no_data(ax, "No accuracy points in results.json")
    ax.set_title("A. Accuracy over training", loc="left", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    set_metric_ylim(ax, all_values(runs, "accuracy", "unused"), floor=0.0, ceiling=1.0)
    if plotted:
        ax.legend(frameon=False, fontsize=8)
    apply_axis_style(ax)


def plot_routing_metric(
    ax,
    runs: Sequence[Dict[str, object]],
    metric: str,
    title: str,
    ylabel: str,
) -> None:
    plotted = False
    values: List[float] = []
    max_modules = 0
    for series in runs:
        mode = str(series.get("routing_mode") or "sparse_top1")
        points = get_points(series, "routing", metric, mode)
        if not points:
            continue
        epochs = [epoch for epoch, _value in points]
        ys = [value for _epoch, value in points]
        values.extend(ys)
        color = routing_color(series)
        ax.plot(
            epochs,
            ys,
            color=color,
            linewidth=2.1,
            marker="o",
            markersize=3.5,
            label=f"{series['label']} ({mode_label(mode)})",
        )
        modules = as_int(series.get("num_modules"))
        if modules:
            max_modules = max(max_modules, modules)
        plotted = True
    if metric == "effective_modules" and max_modules > 0:
        ax.axhline(
            max_modules,
            color="#4b5563",
            linestyle=(0, (2, 2)),
            linewidth=1.0,
            label=f"K={max_modules}",
        )
    if not plotted:
        no_data(ax, f"No {metric} points in results.json")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    if metric == "mi_bits":
        set_metric_ylim(ax, values, floor=0.0)
    elif metric == "effective_modules":
        ceiling = float(max_modules) + 0.25 if max_modules > 0 else None
        set_metric_ylim(ax, values, floor=0.0, ceiling=ceiling)
    if plotted:
        ax.legend(frameon=False, fontsize=8)
    apply_axis_style(ax)


def write_csv(output_dir: Path, name: str, runs: Sequence[Dict[str, object]]) -> Path:
    path = output_dir / f"{name}.csv"
    fieldnames = [
        "run_label",
        "run_dir",
        "epoch",
        "mode",
        "layer",
        "accuracy",
        "mi_bits",
        "effective_modules",
        "module_entropy",
        "ce_loss",
        "routing_loss",
        "weighted_routing_loss",
        "total_loss",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for series in runs:
            rows = series.get("csv_rows", [])
            if not isinstance(rows, list):
                continue
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})
    return path


def make_figure(
    runs: Sequence[Dict[str, object]],
    output_dir: Path,
    name: str,
    formats: Sequence[str],
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 140,
            "savefig.dpi": 220,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    plot_accuracy(axes[0], runs)
    plot_routing_metric(
        axes[1],
        runs,
        "mi_bits",
        "B. Class-module MI",
        "I(Y;M) (bits)",
    )
    plot_routing_metric(
        axes[2],
        runs,
        "effective_modules",
        "C. Effective module count",
        "N_eff",
    )

    written: List[Path] = []
    for fmt in formats:
        path = output_dir / f"{name}.{fmt}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


def resolve_output_dir(args, run_dirs: Sequence[Path]) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    return run_dirs[0] / "figures"


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_dirs = [Path(path).expanduser().resolve() for path in args.run_dirs]
    labels = args.labels or []
    if labels and len(labels) != len(run_dirs):
        raise ValueError("--labels must contain one label per --run-dirs entry")

    payloads = [load_json(run_dir / "results.json") for run_dir in run_dirs]
    used_labels: Dict[str, int] = {}
    runs: List[Dict[str, object]] = []
    for index, (run_dir, payload) in enumerate(zip(run_dirs, payloads)):
        label = labels[index] if labels else default_label(payload, run_dir)
        label = unique_label(label, used_labels)
        layer = infer_layer(payload, args.layer)
        runs.append(extract_run(run_dir, label, layer, args.routing_mode))

    output_dir = resolve_output_dir(args, run_dirs)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = make_figure(runs, output_dir, args.name, args.formats)
    csv_path = write_csv(output_dir, args.name, runs)
    print("Wrote:")
    for path in written:
        print(f"  {path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
