"""Success-guided terrain curriculum contracts used by the TGI adapter."""

import torch

from nazarite.TGI.env.sgs import SuccessGuidedSampler


def test_sgs_preserves_group_priors_before_outcomes() -> None:
    group = torch.tensor([0, 0, 1, 1])
    prior = torch.tensor([0.25, 0.75])
    sampler = SuccessGuidedSampler(
        4,
        "cpu",
        group=group,
        group_prior=prior,
        prev=torch.tensor([-1, -1, -1, -1]),
    )

    probabilities = sampler.probs()
    shares = torch.zeros_like(prior).index_add_(0, group, probabilities)

    assert torch.allclose(shares, prior)
    assert torch.isclose(probabilities.sum(), torch.tensor(1.0))


def test_sgs_neighbor_success_propagates_to_harder_level() -> None:
    sampler = SuccessGuidedSampler(
        2,
        "cpu",
        window=4,
        prev=torch.tensor([-1, 0]),
        neighbor=0.25,
    )
    sampler.record(torch.tensor([0, 0, 0, 0]), torch.ones(4))

    assert torch.allclose(sampler.effective_success(), torch.tensor([1.0, 0.25]))
