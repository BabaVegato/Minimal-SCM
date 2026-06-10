from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from .data import build_loaders
from .model import (
    MODULAR_LAYER_NAMES,
    ScaledCNNSCM,
    parameter_counts,
    set_seed,
    validate_layers,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the scaled_cnn Gaussian-ring SCM experiments on "
            "CIFAR-100 or ImageNet-100."
        )
    )
    parser.add_argument("--dataset", choices=["cifar100", "imagenet100"], required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-100 if needed.")
    parser.add_argument(
        "--imagenet100-split",
        choices=["cmc", "random"],
        default="cmc",
        help="ImageNet-100 class split. The CMC split is bundled.",
    )
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="runs/scaledcnn_scm")

    # SCM routing options
    parser.add_argument("--num-modules", type=int, default=4)
    parser.add_argument("--routing-layers", nargs="+", default=["fc2"])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--gamma",
        "--temperature",
        dest="routing_temperature",
        type=float,
        default=0.3,
        help="SCM routing softmax temperature.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument(
        "--dense-training",
        action="store_true",
        help="Disable top-1 training masks while keeping the routing loss.",
    )

    parser.add_argument("--gaussian-temperature", type=float, default=1.0)
    parser.add_argument("--gaussian-temperature-final", type=float, default=None)
    parser.add_argument("--gaussian-sigma-budget-factor", type=float, default=1.25)
    parser.add_argument("--gaussian-width-temperature", type=float, default=1.0)

    parser.add_argument(
        "--eval-modes",
        nargs="+",
        choices=["dense", "sparse_top1"],
        default=["dense", "sparse_top1"],
    )
    parser.add_argument("--eval-every-epochs", type=int, default=10)
    return parser


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_gaussian_temperature(
    epoch: int,
    epochs: int,
    initial_temperature: float,
    final_temperature: Optional[float],
) -> float:
    # Optional geometric interpolation lets us anneal the Gaussian mask
    # temperature without changing the model definition.
    if final_temperature is None:
        return initial_temperature
    if epochs <= 1:
        return final_temperature
    progress = float(epoch) / float(epochs - 1)
    ratio = final_temperature / initial_temperature
    return initial_temperature * (ratio ** progress)


def build_model(args, num_classes: int) -> ScaledCNNSCM:
    routing_layers = validate_layers(args.routing_layers)
    return ScaledCNNSCM(
        num_classes=num_classes,
        hidden=args.hidden,
        num_modules=args.num_modules,
        routing_temperature=args.routing_temperature,
        routing_layers=routing_layers,
        gaussian_temperature=args.gaussian_temperature,
        gaussian_sigma_budget_factor=args.gaussian_sigma_budget_factor,
        gaussian_width_temperature=args.gaussian_width_temperature,
        train_top1_masking=not args.dense_training,
    )


def _class_module_mi_bits(
    labels: torch.Tensor,
    winners: torch.Tensor,
    *,
    num_classes: int,
    num_modules: int,
) -> float:
    # Mutual information I(Y;M) between ground-truth class Y and the winning
    # module M. This is logged in bits to match the paper figures.
    counts = torch.zeros(num_classes, num_modules, dtype=torch.float64)
    ones = torch.ones_like(labels, dtype=torch.float64)
    counts.index_put_((labels.long(), winners.long()), ones, accumulate=True)
    total = counts.sum().clamp_min(1.0)
    joint = counts / total
    class_prob = joint.sum(dim=1, keepdim=True)
    module_prob = joint.sum(dim=0, keepdim=True)
    expected = class_prob @ module_prob
    mask = joint > 0
    mi_nats = (joint[mask] * torch.log(joint[mask] / expected[mask].clamp_min(1e-12))).sum()
    return float(mi_nats / math.log(2.0))


def _winner_metrics(
    labels: torch.Tensor,
    winners: torch.Tensor,
    *,
    num_classes: int,
    num_modules: int,
) -> Dict[str, object]:
    # N_eff = exp(H(M)) is near K when all modules are used evenly and near 1
    # when routing collapses onto a single module.
    histogram = torch.bincount(winners.long(), minlength=num_modules).to(torch.float64)
    probs = histogram / histogram.sum().clamp_min(1.0)
    entropy = -torch.sum(probs * torch.log(probs.clamp_min(1e-12)))
    return {
        "mi_bits": _class_module_mi_bits(
            labels,
            winners,
            num_classes=num_classes,
            num_modules=num_modules,
        ),
        "effective_modules": float(torch.exp(entropy)),
        "module_entropy": float(entropy),
        "winner_histogram": [int(value) for value in histogram.tolist()],
    }


@torch.no_grad()
def evaluate(
    model: ScaledCNNSCM,
    loader,
    device: torch.device,
    inference_mode: str,
    *,
    routing_layers: Iterable[str],
    num_classes: int,
) -> Dict[str, object]:
    model.eval()
    model.set_inference_mode(inference_mode)
    routing_layers = set(routing_layers)
    correct = 0
    total = 0
    all_labels = []
    layer_winners = {name: [] for name in routing_layers}

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += int(labels.numel())
        labels_cpu = labels.detach().cpu()
        all_labels.append(labels_cpu)

        # SCMLinear stores the most recent winning module during forward().
        # Collect it over the full eval split to compute class-module metrics.
        for name, layer in model.named_scm_layers():
            if name not in routing_layers or not layer.active or layer.last_winners is None:
                continue
            layer_winners[name].append(layer.last_winners.detach().cpu())

    labels = torch.cat(all_labels) if all_labels else torch.empty(0, dtype=torch.long)
    routing = {}
    for name, chunks in layer_winners.items():
        if not chunks:
            continue
        layer = getattr(model, name)
        winners = torch.cat(chunks)
        routing[name] = _winner_metrics(
            labels,
            winners,
            num_classes=num_classes,
            num_modules=layer.num_modules,
        )

    return {
        "accuracy": correct / max(total, 1),
        "routing": routing,
    }


def active_layer_names(model: ScaledCNNSCM) -> List[str]:
    return [name for name, layer in model.named_scm_layers() if layer.active]


def train_one_epoch(
    model: ScaledCNNSCM,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    args,
) -> Dict[str, float]:
    model.train()
    # The Gaussian partition temperature can be constant or annealed per epoch.
    alpha_t = args.alpha
    model.set_gaussian_temperature(
        resolve_gaussian_temperature(
            epoch,
            args.epochs,
            args.gaussian_temperature,
            args.gaussian_temperature_final,
        )
    )

    total_ce = 0.0
    total_route = 0.0
    total_loss = 0.0
    total_h_sample = {name: 0.0 for name in MODULAR_LAYER_NAMES}
    total_h_batch = {name: 0.0 for name in MODULAR_LAYER_NAMES}
    num_batches = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(images)
        ce_loss = criterion(logits, labels)
        route_loss = model.routing_loss()
        # routing_loss is H_sample - H_batch: confident per-sample routing,
        # but balanced module usage over the batch.
        loss = ce_loss + alpha_t * route_loss
        loss.backward()
        optimizer.step()

        # Save entropy terms separately because they are useful diagnostics when
        # checking whether specialization emerges or routing collapses.
        stats = model.get_routing_stats()
        for name in MODULAR_LAYER_NAMES:
            total_h_sample[name] += float(stats[name]["H_sample"])
            total_h_batch[name] += float(stats[name]["H_batch"])

        total_ce += float(ce_loss.detach().cpu())
        total_route += float(route_loss.detach().cpu())
        total_loss += float(loss.detach().cpu())
        num_batches += 1

    denom = max(num_batches, 1)
    active = active_layer_names(model)
    n_active = max(len(active), 1)
    avg_h_sample = sum(total_h_sample[name] for name in active) / denom / n_active
    avg_h_batch = sum(total_h_batch[name] for name in active) / denom / n_active
    return {
        "loss": total_loss / denom,
        "ce_loss": total_ce / denom,
        "routing_loss": total_route / denom,
        "alpha_t": alpha_t,
        "weighted_routing_loss": alpha_t * (total_route / denom),
        "H_sample": avg_h_sample,
        "H_batch": avg_h_batch,
    }


def json_ready_stats(model: ScaledCNNSCM) -> Dict[str, Dict[str, object]]:
    return model.get_routing_stats()


def evaluate_modes(model, loader, device, args) -> Dict[str, Dict[str, object]]:
    return {
        mode: evaluate(
            model,
            loader,
            device,
            mode,
            routing_layers=args.routing_layers,
            num_classes=args.num_classes,
        )
        for mode in args.eval_modes
    }


def save_results(
    output_dir: Path,
    args,
    model: ScaledCNNSCM,
    history: List[Dict[str, object]],
    final_accuracy: Dict[str, float],
    final_eval: Dict[str, Dict[str, object]],
    class_names: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "scaledcnn_scm.pt")
    # Keep the JSON self-contained: it is the only file needed by scm.figures
    # to recreate the Figure-4-style training curves.
    payload = {
        "args": vars(args),
        "architecture": "scaled_cnn",
        "mode": "soft_moe",
        "method": "Sparse Competitive Modules with Gaussian ring",
        "history": history,
        "final_accuracy": final_accuracy,
        "final_eval": final_eval,
        "routing_stats": json_ready_stats(model),
        "class_names": class_names,
        "checkpoint": "scaledcnn_scm.pt",
    }
    with (output_dir / "results.json").open("w") as handle:
        json.dump(payload, handle, indent=2)


def print_run_header(args, device: torch.device, num_classes: int, model: ScaledCNNSCM) -> None:
    counts = parameter_counts(model)
    print(
        f"Device: {device} | Dataset: {args.dataset} | Arch: scaled_cnn | "
        f"Seed: {args.seed}"
    )
    print(f"Params: {counts['total']:,} total, {counts['trainable']:,} trainable")
    print(
        "SCM: "
        f"layers={args.routing_layers}, modules={args.num_modules}, "
        f"alpha={args.alpha}, gamma={args.routing_temperature}, "
        f"train_forward={'dense' if args.dense_training else 'top1'}, "
        f"gaussian_ring=(T={args.gaussian_temperature}, "
        f"budget={args.gaussian_sigma_budget_factor}, "
        f"width_T={args.gaussian_width_temperature}), "
        f"classes={num_classes}"
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.num_classes != 100:
        raise ValueError("This minimal reproduction is intended for 100-class runs.")
    if args.eval_every_epochs < 1:
        raise ValueError("--eval-every-epochs must be >= 1")

    output_dir = Path(args.output_dir)
    set_seed(args.seed)
    device = resolve_device(args.device)
    loaders = build_loaders(args, output_dir)
    model = build_model(args, loaders.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    print_run_header(args, device, loaders.num_classes, model)

    history: List[Dict[str, object]] = []
    for epoch in range(args.epochs):
        train_metrics = train_one_epoch(
            model,
            loaders.train,
            optimizer,
            criterion,
            device,
            epoch,
            args,
        )
        row: Dict[str, object] = {"epoch": epoch + 1, **train_metrics}
        should_eval = (
            (epoch + 1) % args.eval_every_epochs == 0
            or (epoch + 1) == args.epochs
        )
        if should_eval:
            # Full evaluation is intentionally less frequent than training
            # logging; ImageNet-100 eval can be expensive on G5K.
            eval_results = evaluate_modes(model, loaders.test, device, args)
            row["accuracy"] = {
                mode: metrics["accuracy"]
                for mode, metrics in eval_results.items()
            }
            row["routing_eval"] = {
                mode: metrics["routing"]
                for mode, metrics in eval_results.items()
            }
        history.append(row)

        acc_text = ""
        if "accuracy" in row:
            acc_text = " | " + ", ".join(
                f"{mode}={value:.4f}" for mode, value in row["accuracy"].items()
            )
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"CE: {train_metrics['ce_loss']:.4f} | "
            f"L_route: {train_metrics['routing_loss']:.4f} | "
            f"H_samp: {train_metrics['H_sample']:.3f} | "
            f"H_batch: {train_metrics['H_batch']:.3f} | "
            f"alpha_t: {train_metrics['alpha_t']:.4f} | "
            f"alpha*(Hs-Hb): {train_metrics['weighted_routing_loss']:.4f}"
            f"{acc_text}"
        )

    final_eval = evaluate_modes(model, loaders.test, device, args)
    final_accuracy = {
        mode: metrics["accuracy"]
        for mode, metrics in final_eval.items()
    }
    save_results(
        output_dir,
        args,
        model,
        history,
        final_accuracy,
        final_eval,
        loaders.class_names,
    )
    print(
        "Final accuracy: "
        + ", ".join(f"{mode}={value:.4f}" for mode, value in final_accuracy.items())
    )
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
