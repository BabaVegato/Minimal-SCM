from __future__ import annotations

import random
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modular import GAUSSIAN_SIGMA_BUDGET_FACTOR, SCMLinear, validate_layers


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ScaledCNNStem(nn.Module):
    """Scaled CNN stem used by the CIFAR-100/ImageNet-100 experiments."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).view(x.size(0), -1)


class ScaledCNNSCM(nn.Module):
    """Scaled CNN with an SCM-routed fc1-fc2-fc3 head."""

    def __init__(
        self,
        num_classes: int = 100,
        hidden: int = 512,
        num_modules: int = 4,
        routing_layers: Optional[Iterable[str]] = None,
        gaussian_sigma_budget_factor: float = GAUSSIAN_SIGMA_BUDGET_FACTOR,
        train_top1_masking: bool = True,
    ) -> None:
        super().__init__()
        active_layers = set(validate_layers(routing_layers or ["fc2"]))
        self.stem = ScaledCNNStem()
        self.fc1 = SCMLinear(
            2048,
            hidden,
            num_modules,
            gaussian_sigma_budget_factor=gaussian_sigma_budget_factor,
            active="fc1" in active_layers,
            train_top1_masking=train_top1_masking,
        )
        self.fc2 = SCMLinear(
            hidden,
            hidden,
            num_modules,
            gaussian_sigma_budget_factor=gaussian_sigma_budget_factor,
            active="fc2" in active_layers,
            train_top1_masking=train_top1_masking,
        )
        self.fc3 = SCMLinear(
            hidden,
            hidden,
            num_modules,
            gaussian_sigma_budget_factor=gaussian_sigma_budget_factor,
            active="fc3" in active_layers,
            train_top1_masking=train_top1_masking,
        )
        self.fc4 = nn.Linear(hidden, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

    def scm_layers(self) -> Tuple[SCMLinear, SCMLinear, SCMLinear]:
        return self.fc1, self.fc2, self.fc3

    def named_scm_layers(self) -> Tuple[Tuple[str, SCMLinear], ...]:
        return (
            ("fc1", self.fc1),
            ("fc2", self.fc2),
            ("fc3", self.fc3),
        )

    def set_inference_mode(self, mode: str) -> None:
        for layer in self.scm_layers():
            layer.set_inference_mode(mode)

    def set_inference_top_n(self, top_n: int) -> None:
        for layer in self.scm_layers():
            layer.set_inference_top_n(top_n)

    def get_routing_loss_terms(self) -> Dict[str, torch.Tensor]:
        sample_terms = []
        batch_terms = []
        for layer in self.scm_layers():
            if not layer.active:
                continue
            sample_terms.append(layer.current_H_sample)
            batch_terms.append(layer.current_H_batch)
        zero = self.fc4.weight.new_tensor(0.0)
        if not sample_terms:
            return {"sample_entropy": zero, "batch_entropy": zero}
        return {
            "sample_entropy": sum(sample_terms) / len(sample_terms),
            "batch_entropy": sum(batch_terms) / len(batch_terms),
        }

    def routing_loss(self) -> torch.Tensor:
        terms = self.get_routing_loss_terms()
        return terms["sample_entropy"] - terms["batch_entropy"]

    def get_routing_stats(self) -> Dict[str, Dict[str, object]]:
        return {name: layer.routing_stats() for name, layer in self.named_scm_layers()}


def parameter_counts(model: nn.Module) -> Dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable}
