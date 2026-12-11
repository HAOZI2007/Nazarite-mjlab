"""Multivariate Gaussian sampler used by the project CMA-ES."""

import math

import numpy as np


class GaussianSampler:
    """Sample candidates from ``N(mean, sigma**2 * covariance)``."""

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        seed: int = 0,
        population_size: int | None = None,
    ):
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.sigma = float(sigma)
        if self.mean.ndim != 1 or self.mean.size == 0:
            raise ValueError("mean must be a non-empty one-dimensional array")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        self.dimension = self.mean.size
        default_population = max(4, math.floor(4 + 3 * math.log(self.dimension)))
        self.population_size = (
            default_population if population_size is None else int(population_size)
        )
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4")
        self.parent_count = self.population_size // 2
        self.covariance = np.eye(self.dimension, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def ask(self) -> np.ndarray:
        """Return one population with shape ``(population_size, dimension)``."""
        cov = (self.covariance + self.covariance.T) * 0.5
        chol = np.linalg.cholesky(cov)
        z = self.rng.standard_normal((self.population_size, self.dimension))
        return self.mean + self.sigma * (z @ chol.T)
