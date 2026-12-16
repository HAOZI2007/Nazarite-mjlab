"""A compact rank-one plus rank-mu CMA-ES implementation."""

import numpy as np

from Real2Sim.optim.gaussian_sampling import GaussianSampler


def reflect_to_bounds(
    samples: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Reflect Gaussian samples into a box, preserving their evaluated coordinates."""
    values = np.asarray(samples, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if lower.ndim != 1 or upper.shape != lower.shape:
        raise ValueError("Bounds must be one-dimensional arrays with matching shapes")
    if values.shape[-1:] != lower.shape:
        raise ValueError("Sample dimensions must match bounds")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(lower)):
        raise ValueError("Samples and lower bounds must be finite")
    if not np.all(np.isfinite(upper)) or np.any(upper <= lower):
        raise ValueError("Upper bounds must be finite and greater than lower bounds")

    width = upper - lower
    phase = np.mod(values - lower, 2.0 * width)
    return lower + np.where(phase <= width, phase, 2.0 * width - phase)


class CMAES:
    """CMA-ES with ask/update_distribution and caller-sorted candidates."""

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        seed: int = 0,
        population_size: int | None = None,
    ):
        self.sampler = GaussianSampler(mean, sigma, seed, population_size)
        self.n = self.sampler.dimension
        self.lam = self.sampler.population_size
        self.mu = self.sampler.parent_count
        ranks = np.arange(1, self.mu + 1)
        raw_weights = np.log(self.mu + 1) - np.log(ranks)
        self.weights = raw_weights / raw_weights.sum()
        self.mueff = 1.0 / np.sum(self.weights**2)

        self.cc = (4 + self.mueff / self.n) / (self.n + 4 + 2 * self.mueff / self.n)
        self.cs = (self.mueff + 2) / (self.n + self.mueff + 5)
        self.c1 = 2 / ((self.n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1 - self.c1,
            2 * (self.mueff - 2 + 1 / self.mueff) / ((self.n + 2) ** 2 + self.mueff),
        )
        self.damps = (
            1 + 2 * max(0, np.sqrt((self.mueff - 1) / (self.n + 1)) - 1) + self.cs
        )
        self.chi_n = np.sqrt(self.n) * (1 - 1 / (4 * self.n) + 1 / (21 * self.n**2))
        self.p_sigma = np.zeros(self.n)
        self.p_c = np.zeros(self.n)
        self.generation = 0

    def ask(self) -> np.ndarray:
        """Sample a population from the current search distribution."""
        self.sampler.mean = np.asarray(self.sampler.mean, dtype=np.float64)
        return self.sampler.ask()

    def update_distribution(self, candidates_sorted: np.ndarray) -> None:
        """Update the distribution from candidates sorted best to worst."""
        candidates = np.asarray(candidates_sorted, dtype=np.float64)
        expected = (self.lam, self.n)
        if candidates.shape != expected:
            raise ValueError(f"Expected sorted candidates with shape {expected}")
        if not np.all(np.isfinite(candidates)):
            raise ValueError("Candidates must contain only finite values")

        old_mean = self.sampler.mean.copy()
        old_sigma = self.sampler.sigma
        old_cov = self.sampler.covariance.copy()
        parents = candidates[: self.mu]
        y = (parents - old_mean) / old_sigma
        y_w = self.weights @ y
        new_mean = self.weights @ parents

        eigvals, eigvecs = np.linalg.eigh((old_cov + old_cov.T) * 0.5)
        eigvals = np.maximum(eigvals, 1e-14)
        inv_sqrt = (eigvecs * (1 / np.sqrt(eigvals))) @ eigvecs.T
        self.p_sigma = (1 - self.cs) * self.p_sigma + np.sqrt(
            self.cs * (2 - self.cs) * self.mueff
        ) * (inv_sqrt @ y_w)
        path_norm = np.linalg.norm(self.p_sigma)
        correction = np.sqrt(1 - (1 - self.cs) ** (2 * (self.generation + 1)))
        h_sigma = float(path_norm / correction < (1.4 + 2 / (self.n + 1)) * self.chi_n)
        self.p_c = (1 - self.cc) * self.p_c + h_sigma * np.sqrt(
            self.cc * (2 - self.cc) * self.mueff
        ) * y_w

        rank_mu = np.einsum("i,ij,ik->jk", self.weights, y, y)
        new_cov = (
            (1 - self.c1 - self.cmu) * old_cov
            + self.c1
            * (
                np.outer(self.p_c, self.p_c)
                + (1 - h_sigma) * self.cc * (2 - self.cc) * old_cov
            )
            + self.cmu * rank_mu
        )
        new_cov = (new_cov + new_cov.T) * 0.5
        eigvals, eigvecs = np.linalg.eigh(new_cov)
        new_cov = (eigvecs * np.maximum(eigvals, 1e-14)) @ eigvecs.T

        new_sigma = old_sigma * np.exp(
            (self.cs / self.damps) * (path_norm / self.chi_n - 1)
        )
        if not np.isfinite(new_sigma) or new_sigma <= 0:
            raise FloatingPointError("CMA-ES produced an invalid step size")

        self.sampler.mean = new_mean
        self.sampler.sigma = float(new_sigma)
        self.sampler.covariance = (new_cov + new_cov.T) * 0.5
        self.generation += 1
