"""Success-guided terrain sampler from the TGI reference project."""

from __future__ import annotations

import torch


class SuccessGuidedSampler:
    def __init__(
        self,
        num_configs: int,
        device: str,
        window: int = 16,
        target: float = 0.8,
        kappa: float = 5.0,
        temperature: float = 2.0,
        eps: float = 1.0e-8,
        group: torch.Tensor | None = None,
        group_prior: torch.Tensor | None = None,
        prev: torch.Tensor | None = None,
        neighbor: float = 0.25,
    ):
        self.n, self.window = num_configs, window
        self.group, self.group_prior = group, group_prior
        self.target, self.kappa = target, kappa
        self.temperature, self.eps = max(temperature, 1.0), eps
        self.outcomes = torch.zeros(num_configs, window, device=device)
        self.count = torch.zeros(num_configs, dtype=torch.long, device=device)
        self.prev, self.neighbor = prev, neighbor
        self.levels = 0
        if prev is not None:
            indices = torch.arange(num_configs, device=device)
            while bool((indices >= 0).any()):
                indices = torch.where(indices >= 0, prev[indices.clamp(min=0)], indices)
                self.levels += 1

    def success_rate(self) -> torch.Tensor:
        filled = self.count.clamp(max=self.window)
        return self.outcomes.sum(-1) / filled.clamp(min=1)

    def effective_success(self) -> torch.Tensor:
        probability = self.success_rate()
        if self.prev is None or self.neighbor <= 0:
            return probability
        for _ in range(self.levels):
            easier = torch.where(
                self.prev >= 0,
                probability[self.prev.clamp(min=0)],
                torch.zeros_like(probability),
            )
            probability = torch.maximum(probability, self.neighbor * easier)
        return probability

    def probs(self) -> torch.Tensor:
        probability = self.effective_success()
        weight = (probability + self.eps) ** (self.kappa * self.target) * (
            1 - probability + self.eps
        ) ** (self.kappa * (1 - self.target))
        logits = torch.log(weight.clamp(min=self.eps) + self.eps) / self.temperature
        if self.group is None:
            return torch.softmax(logits, 0)
        assert self.group_prior is not None
        exponent = torch.exp(logits - logits.max())
        total = torch.zeros_like(self.group_prior).index_add_(0, self.group, exponent)
        return self.group_prior[self.group] * exponent / total[self.group]

    def record(self, config_ids: torch.Tensor, success: torch.Tensor) -> None:
        ids, order = torch.sort(config_ids, stable=True)
        positions = torch.arange(len(ids), device=ids.device)
        first = torch.full(
            (self.n,), len(ids), device=ids.device, dtype=torch.long
        ).scatter_reduce(0, ids, positions, "amin")
        slots = (self.count[ids] + positions - first[ids]) % self.window
        self.outcomes[ids, slots] = success[order].float()
        self.count.index_add_(0, ids, torch.ones_like(ids))

    def sample(self, count: int) -> torch.Tensor:
        return torch.multinomial(self.probs(), count, replacement=True)

    def stats(self) -> dict[str, float]:
        probs, success = self.probs(), self.success_rate()
        visited = self.count > 0
        return {
            "eff_configs": float(
                torch.exp(-(probs * probs.clamp(min=1e-30).log()).sum())
            ),
            "mean_success": (float(success[visited].mean()) if visited.any() else 0.0),
            "visited": float(visited.float().mean()),
            "p_target_band": float(probs[(success > 0.3) & (success < 0.9)].sum()),
        }
