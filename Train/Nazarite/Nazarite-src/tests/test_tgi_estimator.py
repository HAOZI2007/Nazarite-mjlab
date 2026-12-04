"""Contracts for the XZ1 TGI velocity estimator."""

import numpy as np
import torch

from nazarite.TGI.estimator.dataset import EpisodeDataset
from nazarite.TGI.estimator.networks import LinVelEstimator


def test_estimator_accepts_window_and_flat_inputs_with_saved_normalization():
    model = LinVelEstimator()
    model.set_normalization(
        torch.full((57,), 0.25),
        torch.full((57,), 2.0),
        torch.tensor([0.1, -0.2, 0.3]),
        torch.tensor([0.5, 0.6, 0.7]),
    )
    window = torch.randn(3, 4, 57)

    window_output = model(window)
    flat_output = model(window.flatten(1))

    assert window_output.shape == (3, 3)
    torch.testing.assert_close(window_output, flat_output)
    assert "input_mean" in model.state_dict()
    assert "target_std" in model.state_dict()


def test_episode_dataset_validates_and_loads_episode_windows(tmp_path):
    x = np.zeros((5, 4, 57), dtype=np.float32)
    y = np.ones((5, 3), dtype=np.float32)
    episode = tmp_path / "episode.npz"
    np.savez(episode, x=x, target_v_base=y)

    dataset = EpisodeDataset([episode])

    assert len(dataset) == 5
    sample_x, sample_y = dataset[0]
    assert sample_x.shape == (4, 57)
    torch.testing.assert_close(sample_y, torch.ones(3))
