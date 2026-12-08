"""
Actor-critic for the 3D rescue drone.

The trunk is the same shape as the network of the earlier 2D REINFORCE baseline
(64 -> 256 -> 512 -> 256 -> 64, LeakyReLU) so this is recognisably the same model,
widened at the input for the ray observations and with two changes:

1. A critic. REINFORCE weighted every log-prob by the raw return; PPO weights it by
   an advantage, which needs a value estimate. Without it the only baseline available
   is the episode mean, which is what per-episode return normalisation was doing.

2. log_std is a free parameter instead of a network output. The old head produced
   sigma as exp(net(obs)), which lets the policy drive sigma toward zero in states it
   happens to like early on, collapsing exploration before it has seen much. A
   state-independent log_std with a floor is the standard choice and is far harder
   to destabilise.

   It also needs a CEILING. Actions are clipped to [-1, 1] by the env, so noise
   beyond that costs the policy nothing it can see, while the entropy bonus pays for
   it on every update. In the aperture run log_std drifted from -0.7 to about -0.37
   (entropy 2.25 -> 3.16) between 350k and 1.29M steps, and success at difficulty
   0.65 fell from 31% to 5%. The ceiling of -0.6 (sigma 0.55) stops that drift.
"""
import numpy as np
import torch
from torch import nn


def _mlp(sizes, out_gain):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, gain=out_gain if last else np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not last:
            layers.append(nn.LeakyReLU())
    return nn.Sequential(*layers)


class _MapNet(nn.Module):
    """Vector inputs + a top-down memory map (sensor "v2").

    The map (C x 16 x 16) goes through a small CNN to 64 features, which are
    concatenated with the vector inputs and fed to the usual trunk. The map is
    the last C*H*W entries of the observation.
    """
    ENC = 64

    def __init__(self, vec_dim, map_shape, trunk, out_dim, out_gain):
        super().__init__()
        c, h, w = map_shape
        self.vec_dim, self.map_shape = vec_dim, tuple(map_shape)
        self.enc = nn.Sequential(
            nn.Conv2d(c, 16, 3, padding=1), nn.LeakyReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.LeakyReLU(),    # 8 x 8
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.LeakyReLU(),    # 4 x 4
            nn.Flatten(),
            nn.Linear(32 * ((h + 3) // 4) * ((w + 3) // 4), self.ENC), nn.LeakyReLU())
        self.mlp = _mlp([vec_dim + self.ENC, *trunk, out_dim], out_gain=out_gain)

    def forward(self, obs):
        v = obs[..., :self.vec_dim]
        m = obs[..., self.vec_dim:].reshape(-1, *self.map_shape)
        return self.mlp(torch.cat([v, self.enc(m)], dim=-1))


class ActorCritic(nn.Module):
    TRUNK = [64, 256, 512, 256, 64]

    def __init__(self, obs_dim, act_dim, log_std_init=-0.7, log_std_min=-1.4,
                 log_std_max=-0.6, map_shape=None):
        super().__init__()
        self.act_dim = act_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        if map_shape is None:
            # sensor "v1": plain MLPs, parameter names unchanged so every older
            # checkpoint still loads.
            self.actor = _mlp([obs_dim, *self.TRUNK, act_dim], out_gain=0.01)
            self.critic = _mlp([obs_dim, *self.TRUNK, 1], out_gain=1.0)
        else:
            vec_dim = obs_dim - int(np.prod(map_shape))
            self.actor = _MapNet(vec_dim, map_shape, self.TRUNK, act_dim, out_gain=0.01)
            self.critic = _MapNet(vec_dim, map_shape, self.TRUNK, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def dist(self, obs):
        mu = self.actor(obs)
        std = torch.exp(self.log_std.clamp(self.log_std_min, self.log_std_max)).expand_as(mu)
        return torch.distributions.Normal(mu, std)

    @torch.no_grad()
    def act(self, obs):
        """Sample an action. Returns action, log-prob, value -- all detached."""
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, obs):
        return self.actor(obs)

    def evaluate(self, obs, act):
        """Re-score stored actions under the current parameters (the PPO ratio)."""
        d = self.dist(obs)
        return (d.log_prob(act).sum(-1),
                d.entropy().sum(-1),
                self.critic(obs).squeeze(-1))


class RunningNorm:
    """Welford normaliser for observations. Frozen at evaluation time.

    Normalises the first `dim` columns only; any further columns (the v2 memory
    map, already in [0, 1]) pass through unchanged. Per-cell normalisation of
    the map would blow rarely-changing cells up to the clip value.
    """

    def __init__(self, dim, clip=8.0):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4
        self.clip = clip
        self.frozen = False

    def update(self, x):
        if self.frozen:
            return
        x = np.atleast_2d(x)[:, :len(self.mean)]
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m_a, m_b = self.var * self.count, bv * bc
        self.var = (m_a + m_b + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        n = len(self.mean)
        v = np.clip((x[..., :n] - self.mean) / np.sqrt(self.var + 1e-8),
                    -self.clip, self.clip)
        if x.shape[-1] == n:
            return v.astype(np.float32)
        return np.concatenate([v, x[..., n:]], axis=-1).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]
