import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as functional

from torch import Tensor

class CatELU(nn.Module):
    """Apply ELU to a tensor and its negation, doubling the feature dimension."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.elu = nn.ELU(inplace=inplace)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.dim() < 2:
            raise ValueError(f"CatELU expects a feature dimension, got shape {tuple(value.shape)}.")
        return torch.cat((self.elu(value), self.elu(-value)), dim=-1)


class L2Norm(nn.Module):
    """Normalize the last dimension to unit L2 norm."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return functional.normalize(value, p=2.0, dim=-1)


class SimNorm(nn.Module):
    """Normalize fixed-size latent groups with a simplex softmax."""

    def __init__(self, group_dim: int = 8) -> None:
        super().__init__()
        self.group_dim = int(group_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] % self.group_dim != 0:
            raise ValueError(
                f"SimNorm input dimension {value.shape[-1]} must be divisible by group_dim {self.group_dim}."
            )
        shape = value.shape
        normalized = functional.softmax(value.reshape(*shape[:-1], -1, self.group_dim), dim=-1)
        return normalized.reshape(*shape)

    def __repr__(self) -> str:
        return f"SimNorm(group_dim={self.group_dim})"

class NormStatistics(NamedTuple):
    """设备上的批次总体统计；finite仅覆盖参与累计的样本。"""

    sample_count: Tensor
    mean: Tensor
    variance: Tensor
    finite: Tensor


class RunningNorm(nn.Module):
    """按参考实现合并总体方差；前向固定统计，不隐式更新。"""

    # Tell static checkers these dynamically registered buffers are tensors.
    mean: Tensor
    var: Tensor
    count: Tensor

    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def prepare_update(self, values: Tensor, mask: Tensor | None = None) -> NormStatistics:
        """固定形状归约，不读取设备条件，也不修改已有统计。"""
        values = values.reshape(-1, self.mean.numel())
        if values.shape[0] == 0:
            return NormStatistics(self.count.new_zeros(()), torch.zeros_like(self.mean), torch.zeros_like(self.var),
                                  torch.ones((), dtype=torch.bool, device=values.device))
        if mask is None:
            variance, mean = torch.var_mean(values, dim=0, correction=0)
            return NormStatistics(self.count.new_full((), values.shape[0]), mean, variance, torch.isfinite(values).all())
        count = mask.sum().to(self.count.dtype)
        safe = torch.where(mask[:, None], values, 0)
        mean = safe.sum(dim=0) / count.clamp_min(1)
        centered = torch.where(mask[:, None], values - mean, 0)
        variance = centered.square().sum(dim=0) / count.clamp_min(1)
        return NormStatistics(count, mean, variance, torch.isfinite(safe).all())

    @torch.no_grad()
    def apply_update(self, statistics: NormStatistics):
        """调用方已统一检查finite；原位提交且空批次不改变任何统计。"""
        count = statistics.sample_count
        mean = statistics.mean
        variance = statistics.variance
        total = self.count + count
        difference = mean - self.mean
        updated_var = (self.var * self.count + variance * count + difference.square() * self.count * count / total) / total
        updated_mean = self.mean + difference * count / total
        active = count > 0
        self.var.copy_(torch.where(active, updated_var, self.var))
        self.mean.copy_(torch.where(active, updated_mean, self.mean))
        self.count.copy_(torch.where(active, total, self.count))

    @torch.no_grad()
    def update(self, values: Tensor, mask: Tensor | None = None):
        """独立调用入口保留即时有限性检查；采集使用准备和提交接口合并检查。"""
        statistics = self.prepare_update(values, mask)
        if not statistics.finite:
            raise FloatingPointError("Normalization data contains non-finite values")
        self.apply_update(statistics)

    def forward(self, values: Tensor) -> Tensor:
        return ((values - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-10.0, 10.0)

    def unnormalize(self, values: Tensor) -> Tensor:
        return values * (self.var.sqrt() + 1e-6) + self.mean

def get_activation(name: str) -> nn.Module:
    """Resolve the activation names supported by the reference MoE implementation."""
    activations: dict[str, type[nn.Module]] = {
        "elu": nn.ELU,
        "selu": nn.SELU,
        "relu": nn.ReLU,
        "crelu": nn.ReLU,
        "lrelu": nn.LeakyReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "cat_elu": CatELU,
    }
    try:
        return activations[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unsupported MoE activation {name!r}; expected one of {sorted(activations)}.") from exc


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        hidden_dims: tuple[int, ...] | list[int],
        activation: str = "elu",
        last_activation: str | None = None,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("MoE MLP requires at least one hidden layer.")

        layers: list[nn.Module] = []
        last_dim = int(input_dim)

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim,int(hidden_dim)))
            layers.append(get_activation(activation))
            last_dim = hidden_dim * (2 if activation.lower() == "cat_elu" else 1)

        if isinstance(output_dim, int):
            layers.append(nn.Linear(last_dim, output_dim))
        else:
            output_shape = tuple(int(dim) for dim in output_dim)
            layers.append(nn.Linear(last_dim, math.prod(output_shape)))
            layers.append(nn.Unflatten(dim=-1, unflattened_size=output_shape))

        if last_activation is not None:
            layers.append(get_activation(last_activation))
        self.network = nn.Sequential(*layers)
        self.use_bf16 = False

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return self.network(value).float()
        return self.network(value)

class Experts(nn.Module):
    def __init__(
        self,
        expert_num: int,
        input_dim: int,
        backbone_hidden_dims: tuple[int, ...] | list[int],
        expert_hidden_dim: int,
        output_dim: int,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.expert_num = int(expert_num)
        self.output_dim = int(output_dim)

        self.backbone = MLP(
            input_dim,
            self.expert_num * int(expert_hidden_dim),
            backbone_hidden_dims,
            activation,
            last_activation=activation,
        )

        activation_multiplier = 2 if activation.lower() == "cat_elu" else 1
        self.experts = nn.Conv1d(
            in_channels=self.expert_num * int(expert_hidden_dim) * activation_multiplier,
            out_channels=self.expert_num * self.output_dim,
            kernel_size=1,
            groups=self.expert_num,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        shared_features = self.backbone(value).reshape(
            -1, self.expert_num, self.experts.weight.shape[1]
        )
        expert_weights = self.experts.weight.reshape(
            self.expert_num, self.output_dim, -1
        ).transpose(1, 2)
        expert_outputs = torch.bmm(shared_features.transpose(0, 1), expert_weights).transpose(0, 1)
        expert_bias = self.experts.bias
        assert expert_bias is not None
        return expert_outputs + expert_bias.reshape(1, self.expert_num, self.output_dim)


class Moe(nn.Module):
    def __init__(
        self,
        expert_num: int,
        input_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        output_dim: int,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if len(hidden_dims) < 2:
            raise ValueError("MoE hidden_dims must contain a backbone and an expert hidden dimension.")

        self.experts = Experts(
            expert_num=expert_num,
            input_dim=input_dim,
            backbone_hidden_dims=hidden_dims[:-1],
            expert_hidden_dim=hidden_dims[-1],
            output_dim=output_dim,
            activation=activation,
        )
        self.gating_network = nn.Sequential(
            # The reference uses hidden_dims[:-1] for the gate.  The final
            # width belongs to each expert's hidden representation.
            MLP(input_dim, expert_num, hidden_dims[:-1], activation),
            nn.Softmax(dim=-1),
        )

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.gating_network(value)
        expert_outputs = self.experts(value)
        output = torch.sum(weights.unsqueeze(-1) * expert_outputs, dim=1)
        return output, weights

__all__ = ["CatELU", "Experts", "L2Norm", "MLP", "Moe", "SimNorm", "get_activation"]

        
            
