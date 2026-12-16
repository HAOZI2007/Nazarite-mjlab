"""Numerical regression tests for the project-owned CMA-ES implementation."""

import numpy as np

from Real2Sim.optim import CMAES
from Real2Sim.optim.cma_es import reflect_to_bounds


def _minimize(function, initial_mean, sigma, target_loss, max_generations, seed=7):
    optimizer = CMAES(np.asarray(initial_mean, dtype=np.float64), sigma, seed=seed)
    best_loss = np.inf
    best_candidate = None

    for _ in range(max_generations):
        candidates = optimizer.ask()
        losses = np.asarray([function(candidate) for candidate in candidates])
        order = np.argsort(losses)
        optimizer.update_distribution(candidates[order])

        if losses[order[0]] < best_loss:
            best_loss = float(losses[order[0]])
            best_candidate = candidates[order[0]].copy()

        covariance = optimizer.sampler.covariance
        assert np.all(np.isfinite(covariance))
        assert np.linalg.eigvalsh(covariance).min() > 0
        assert np.isfinite(optimizer.sampler.sigma)
        assert optimizer.sampler.sigma > 0

        if best_loss <= target_loss:
            break

    assert best_candidate is not None
    return best_loss, best_candidate


def test_minimizes_sphere():
    loss, candidate = _minimize(
        lambda x: x @ x,
        initial_mean=[4, -3, 2, 5, -1],
        sigma=2.0,
        target_loss=1e-10,
        max_generations=250,
    )

    assert loss <= 1e-10
    assert np.linalg.norm(candidate) <= 1e-5


def test_adapts_to_ill_conditioned_ellipsoid():
    scales = np.logspace(0, 6, 5)
    loss, _ = _minimize(
        lambda x: np.sum(scales * x**2),
        initial_mean=[3, -2, 1, 4, -3],
        sigma=1.5,
        target_loss=1e-8,
        max_generations=500,
    )

    assert loss <= 1e-8


def test_minimizes_rosenbrock_valley():
    def rosenbrock(x):
        return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)

    loss, candidate = _minimize(
        rosenbrock,
        initial_mean=[-2, 2, -1.5, 2],
        sigma=1.2,
        target_loss=1e-7,
        max_generations=1000,
    )

    assert loss <= 1e-7
    np.testing.assert_allclose(candidate, np.ones(4), atol=1e-3)


def test_learns_rotated_quadratic_axes_and_shifted_optimum():
    rng = np.random.default_rng(123)
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    curvature = rotation @ np.diag(np.logspace(0, 4, 6)) @ rotation.T
    optimum = np.array([1.5, -0.7, 2.0, 0.3, -1.2, 0.8])

    def objective(x):
        offset = x - optimum
        return offset @ curvature @ offset

    loss, candidate = _minimize(
        objective,
        initial_mean=np.zeros(6),
        sigma=2.0,
        target_loss=1e-8,
        max_generations=700,
    )

    assert loss <= 1e-8
    np.testing.assert_allclose(candidate, optimum, atol=1e-3)


def test_reflects_samples_into_bounds():
    samples = np.array([[-3.5, -1.0, 0.5, 2.0, 4.5]])
    bounded = reflect_to_bounds(samples, np.full(5, -1.0), np.ones(5))

    np.testing.assert_allclose(bounded, [[0.5, -1.0, 0.5, 0.0, 0.5]])


def test_bounded_cma_es_can_optimize_at_a_bound():
    optimizer = CMAES(np.zeros(2), sigma=0.5, seed=11, population_size=20)
    lower = np.full(2, -1.0)
    upper = np.ones(2)
    optimum = np.array([1.0, -1.0])
    best_loss = np.inf
    best_candidate = None

    for _ in range(180):
        candidates = reflect_to_bounds(optimizer.ask(), lower, upper)
        losses = np.sum((candidates - np.array([1.8, -1.7])) ** 2, axis=1)
        order = np.argsort(losses)
        optimizer.update_distribution(candidates[order])
        if losses[order[0]] < best_loss:
            best_loss = float(losses[order[0]])
            best_candidate = candidates[order[0]].copy()

    assert best_candidate is not None
    np.testing.assert_allclose(best_candidate, optimum, atol=0.03)
