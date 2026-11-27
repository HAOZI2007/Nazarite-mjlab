"""Shared FR-Net VAE targets and PPO likelihoods used by Go2 recovery."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from nazarite.rl.fr_net.frnet_actor import FRNetActor
from nazarite.rl.fr_net.frnet_ppo import FRNetPPO


def test_vae_next_frame_alignment_reset_mask_gradients_and_policy_replay():
    """Next targets survive shuffling/end of rollout without crossing resets."""

    def observations(time):
        return TensorDict(
            {
                "actor": torch.full((2, 210), float(time)),
                "critic": torch.zeros(2, 3),
                "frnet_aux": torch.cat((torch.ones(2, 4), torch.zeros(2, 13)), -1),
                "frnet_proprio": torch.full((2, 42), float(time + 10)),
            },
            batch_size=[2],
        )

    obs = observations(0)
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = FRNetActor(
        obs,
        groups,
        "actor",
        12,
        hidden_dims=(32,),
        mcp_hidden_dims=(32,),
        decoder_hidden_dims=(32,),
        use_vae=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8},
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(32,))
    storage = RolloutStorage("rl", 2, 2, obs, [12])
    alg = FRNetPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=1)
    with torch.no_grad():
        for time in range(2):
            alg.act(observations(time))
            alg.process_env_step(
                observations(time + 1),
                torch.zeros(2),
                torch.tensor([False, time == 0]),
                {},
            )
    assert "frnet_next_proprio" not in obs
    torch.testing.assert_close(
        storage.observations["frnet_next_proprio"][0, 0], torch.full((42,), 11.0)
    )
    assert not storage.observations["frnet_next_valid"][0, 1].item()
    assert storage.observations["frnet_next_proprio"][0, 1].eq(0).all()
    # The final transition uses obs at t+1, even beyond the rollout boundary.
    assert storage.observations["frnet_next_proprio"][1].eq(12).all()
    batch = next(storage.mini_batch_generator(1, 1))
    sample = batch.observations
    assert sample is not None
    valid = sample["frnet_next_valid"].squeeze(-1)
    torch.testing.assert_close(
        sample["frnet_next_proprio"][valid, 0], sample["actor"][valid, 0] + 11
    )
    actor(sample, stochastic_output=True)
    assert batch.actions is not None
    old_log_prob = actor.get_output_log_prob(batch.actions).detach().clone()
    rec, kl = alg._vae_losses(sample)
    assert torch.isfinite(rec + kl) and kl > 0
    (rec + 0.01 * kl).backward()
    assert actor.mcp_decoder is not None and actor.latent_logvar_head is not None
    for module in (actor.mcp_decoder, actor.latent_logvar_head):
        gradients = [p.grad for p in module.parameters()]
        assert all(grad is not None for grad in gradients)
        assert sum(grad.abs().sum() for grad in gradients if grad is not None) > 0
    # Resampling the decoder must never change PPO's action likelihood.
    actor(sample, stochastic_output=True)
    torch.testing.assert_close(actor.get_output_log_prob(batch.actions), old_log_prob)
    sample["frnet_next_valid"] = torch.zeros_like(sample["frnet_next_valid"])
    rec, kl = alg._vae_losses(sample)
    assert rec.item() == 0 and torch.isfinite(kl)
