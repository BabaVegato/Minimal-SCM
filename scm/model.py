from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


MODULAR_LAYER_NAMES = ("fc1", "fc2", "fc3")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_layers(layer_names: Optional[Iterable[str]]) -> List[str]:
    names = list(layer_names or MODULAR_LAYER_NAMES)
    invalid = [name for name in names if name not in MODULAR_LAYER_NAMES]
    if invalid:
        raise ValueError(
            f"Unsupported routing layer(s) {invalid}; expected one of "
            f"{MODULAR_LAYER_NAMES}."
        )
    return names


def gaussian_module_memberships(
    size: int,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    temperature: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    positions = torch.arange(size, device=device, dtype=dtype) / max(size, 1)
    centers = torch.remainder(centers.to(device=device, dtype=dtype), 1.0)
    sigmas = sigmas.to(device=device, dtype=dtype).clamp(min=1e-6)
    phase = 2.0 * math.pi * (positions.unsqueeze(1) - centers.unsqueeze(0))
    circular_dist_sq = (1.0 - torch.cos(phase)) / (2.0 * math.pi * math.pi)
    log_affinity = -0.5 * (circular_dist_sq / torch.square(sigmas.unsqueeze(0)))
    return F.softmax(log_affinity / temperature, dim=1)


class GaussianModuleLayout(nn.Module):
    """Fixed-center ring Gaussian module layout with learnable widths."""

    SIGMA_FLOOR_BUDGET_SHARE = 0.1

    def __init__(
        self,
        num_modules: int,
        temperature: float = 1.0,
        sigma_budget_factor: float = 1.25,
        width_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if num_modules <= 0:
            raise ValueError("num_modules must be positive")
        if temperature <= 0:
            raise ValueError("gaussian temperature must be positive")
        if sigma_budget_factor <= 0:
            raise ValueError("gaussian sigma budget factor must be positive")
        if width_temperature <= 0:
            raise ValueError("gaussian width temperature must be positive")

        self.num_modules = int(num_modules)
        self.temperature = float(temperature)
        self.sigma_budget_factor = float(sigma_budget_factor)
        self.width_temperature = float(width_temperature)
        self.register_buffer(
            "centers",
            torch.arange(num_modules, dtype=torch.float32) / max(num_modules, 1),
        )

        spacing = 1.0 / max(num_modules, 1)
        self.total_sigma_budget = spacing * self.sigma_budget_factor
        average_sigma_budget = self.total_sigma_budget / max(num_modules, 1)
        self.sigma_floor = self.SIGMA_FLOOR_BUDGET_SHARE * average_sigma_budget
        if self.total_sigma_budget <= self.num_modules * self.sigma_floor:
            raise ValueError("sigma budget is too small for the configured floor")

        self.width_logits = nn.Parameter(torch.zeros(num_modules, dtype=torch.float32))

    def set_temperature(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("gaussian temperature must be positive")
        self.temperature = float(temperature)

    def get_sigmas(self) -> torch.Tensor:
        if self.num_modules == 1:
            return self.centers.new_tensor([self.total_sigma_budget])
        shares = F.softmax(self.width_logits / self.width_temperature, dim=0)
        distributable = self.total_sigma_budget - self.num_modules * self.sigma_floor
        return self.sigma_floor + distributable * shares

    def get_memberships(
        self,
        size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return gaussian_module_memberships(
            size,
            self.centers,
            self.get_sigmas(),
            self.temperature,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def summary(self, size: int) -> Dict[str, object]:
        scale = max(size, 1)
        sigma_floor = self.sigma_floor * scale
        sigma_max = (
            self.total_sigma_budget - (self.num_modules - 1) * self.sigma_floor
        ) * scale
        return {
            "gaussian_modules": True,
            "gaussian_topology": "ring",
            "gaussian_temperature": self.temperature,
            "gaussian_width_temperature": self.width_temperature,
            "gaussian_sigma_budget_factor": self.sigma_budget_factor,
            "gaussian_sigma_bounds": [round(sigma_floor, 4), round(sigma_max, 4)],
            "gaussian_centers_fixed": True,
            "gaussian_centers": [
                round(float(value) * scale, 4)
                for value in torch.remainder(self.centers.detach().cpu(), 1.0)
            ],
            "gaussian_sigmas": [
                round(float(value) * scale, 4)
                for value in self.get_sigmas().detach().cpu()
            ],
        }


class SCMLinear(nn.Module):
    """Linear layer with energy routing and Gaussian ring module masks."""

    VALID_INFERENCE_MODES = ("dense", "sparse_top1", "sparse_topk")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modules: int,
        routing_temperature: float,
        *,
        gaussian_temperature: float,
        gaussian_sigma_budget_factor: float,
        gaussian_width_temperature: float,
        active: bool = True,
        train_top1_masking: bool = True,
    ) -> None:
        super().__init__()
        if routing_temperature <= 0:
            raise ValueError("routing temperature must be positive")

        self.layer = nn.Linear(in_features, out_features, bias=False)
        self.num_modules = int(num_modules)
        self.temperature = float(routing_temperature)
        self.active = bool(active)
        self.train_top1_masking = bool(train_top1_masking)
        self.inference_mode = "dense"
        self.inference_top_n = 1
        self.partition = GaussianModuleLayout(
            num_modules,
            temperature=gaussian_temperature,
            sigma_budget_factor=gaussian_sigma_budget_factor,
            width_temperature=gaussian_width_temperature,
        )
        self.current_H_sample = torch.tensor(0.0)
        self.current_H_batch = torch.tensor(0.0)
        self.last_winners: Optional[torch.Tensor] = None
        self.last_scores: Optional[torch.Tensor] = None
        self.last_routing_probs: Optional[torch.Tensor] = None

    def get_module_memberships(
        self,
        size: Optional[int] = None,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        size = self.layer.out_features if size is None else size
        device = self.layer.weight.device if device is None else device
        dtype = self.layer.weight.dtype if dtype is None else dtype
        return self.partition.get_memberships(size, device=device, dtype=dtype)

    def set_gaussian_temperature(self, temperature: float) -> None:
        self.partition.set_temperature(temperature)

    def get_gaussian_temperature(self) -> float:
        return self.partition.temperature

    def set_inference_mode(self, mode: str) -> None:
        if mode not in self.VALID_INFERENCE_MODES:
            raise ValueError(
                f"Unsupported inference mode {mode!r}; expected one of "
                f"{self.VALID_INFERENCE_MODES}."
            )
        self.inference_mode = mode

    def set_inference_top_n(self, top_n: int) -> None:
        top_n = int(top_n)
        if top_n < 1 or top_n > self.num_modules:
            raise ValueError(f"top_n must be in [1, {self.num_modules}]")
        self.inference_top_n = top_n

    def _compute_module_energy(
        self,
        output: torch.Tensor,
        memberships: torch.Tensor,
    ) -> torch.Tensor:
        masked = (output.unsqueeze(-1) * memberships.unsqueeze(0)).transpose(1, 2)
        return torch.linalg.vector_norm(F.relu(masked), ord=2, dim=2) + 1e-8

    def _compute_routing(
        self,
        output: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        memberships = self.get_module_memberships(
            size=output.shape[1],
            device=output.device,
            dtype=output.dtype,
        )
        energy = self._compute_module_energy(output, memberships)
        scores = energy / self.temperature
        probs = F.softmax(scores, dim=1)
        return memberships, energy, scores, probs

    def _set_current_stats(self, probs: torch.Tensor) -> None:
        log_probs = torch.log(probs + 1e-8)
        self.current_H_sample = -torch.mean(torch.sum(probs * log_probs, dim=1))
        mean_probs = probs.mean(dim=0)
        self.current_H_batch = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8))

    def _topk_module_mask(
        self,
        probs: torch.Tensor,
        scores: torch.Tensor,
        top_n: int,
    ) -> torch.Tensor:
        top_n = min(max(int(top_n), 1), self.num_modules)
        indices = scores.topk(top_n, dim=1).indices
        selected_probs = probs.gather(1, indices)
        normalized = selected_probs / selected_probs.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-8)
        mask = torch.zeros_like(probs)
        mask.scatter_(1, indices, normalized)
        return mask

    def _module_mask_to_neurons(
        self,
        module_mask: torch.Tensor,
        memberships: torch.Tensor,
    ) -> torch.Tensor:
        return module_mask @ memberships.transpose(0, 1)

    def _sparse_output(
        self,
        output: torch.Tensor,
        memberships: torch.Tensor,
        probs: torch.Tensor,
        scores: torch.Tensor,
        *,
        top_n: int,
    ) -> torch.Tensor:
        module_mask = self._topk_module_mask(probs, scores, top_n)
        return output * self._module_mask_to_neurons(module_mask, memberships)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.layer(x)
        if not self.active:
            self.last_winners = None
            self.last_scores = None
            self.last_routing_probs = None
            return output

        memberships, _energy, scores, probs = self._compute_routing(output)
        self.last_winners = scores.detach().argmax(dim=1)
        self.last_scores = scores.detach()
        self.last_routing_probs = probs.detach()

        if self.training:
            self._set_current_stats(probs)
            if self.train_top1_masking:
                return self._sparse_output(
                    output,
                    memberships,
                    probs,
                    scores,
                    top_n=1,
                )
            return output

        if self.inference_mode == "dense":
            return output
        top_n = 1 if self.inference_mode == "sparse_top1" else self.inference_top_n
        return self._sparse_output(output, memberships, probs, scores, top_n=top_n)

    def routing_stats(self) -> Dict[str, object]:
        stats = {
            "active": self.active,
            "num_modules": self.num_modules,
            "H_sample": float(self.current_H_sample.detach().cpu()),
            "H_batch": float(self.current_H_batch.detach().cpu()),
            "gate_mode": "top1",
            "inference_mode": self.inference_mode,
            "inference_top_n": self.inference_top_n,
            "winner_histogram": self._winner_histogram(),
        }
        stats.update(self.partition.summary(self.layer.out_features))
        return stats

    def _winner_histogram(self) -> Optional[List[int]]:
        if self.last_winners is None:
            return None
        counts = torch.bincount(self.last_winners.cpu(), minlength=self.num_modules)
        return [int(value) for value in counts.tolist()]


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
        routing_temperature: float = 0.3,
        routing_layers: Optional[Iterable[str]] = None,
        gaussian_temperature: float = 1.0,
        gaussian_sigma_budget_factor: float = 1.25,
        gaussian_width_temperature: float = 1.0,
        train_top1_masking: bool = True,
    ) -> None:
        super().__init__()
        active_layers = set(validate_layers(routing_layers or ["fc2"]))
        self.stem = ScaledCNNStem()
        self.fc1 = SCMLinear(
            2048,
            hidden,
            num_modules,
            routing_temperature,
            gaussian_temperature=gaussian_temperature,
            gaussian_sigma_budget_factor=gaussian_sigma_budget_factor,
            gaussian_width_temperature=gaussian_width_temperature,
            active="fc1" in active_layers,
            train_top1_masking=train_top1_masking,
        )
        self.fc2 = SCMLinear(
            hidden,
            hidden,
            num_modules,
            routing_temperature,
            gaussian_temperature=gaussian_temperature,
            gaussian_sigma_budget_factor=gaussian_sigma_budget_factor,
            gaussian_width_temperature=gaussian_width_temperature,
            active="fc2" in active_layers,
            train_top1_masking=train_top1_masking,
        )
        self.fc3 = SCMLinear(
            hidden,
            hidden,
            num_modules,
            routing_temperature,
            gaussian_temperature=gaussian_temperature,
            gaussian_sigma_budget_factor=gaussian_sigma_budget_factor,
            gaussian_width_temperature=gaussian_width_temperature,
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

    def set_gaussian_temperature(self, temperature: float) -> None:
        for layer in self.scm_layers():
            layer.set_gaussian_temperature(temperature)

    def get_gaussian_temperature(self) -> float:
        return self.fc1.get_gaussian_temperature()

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
