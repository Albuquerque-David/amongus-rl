"""A features extractor for Stable-Baselines3 that reads the observation's images (the local `map`, the game's `minimap` and, if asked for, `ship`) with a small CNN each and the rest of
the (flat) observation with a linear layer.

The flat observation of `crew_task_env.CrewTaskEnv` is [everything else | image 1 | image 2 | ... | extras]: this module cuts it at those places.
"""

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


def _cnn(layers: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(layers, 16, 5, stride=2, padding=2), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())


class MapExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, n_before: int, images: list, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        self.n_before = n_before
        self.images = [tuple(int(d) for d in shp) for shp in images]   # (layers, height, width) of each image, in order
        self.sizes = [c * h * w for c, h, w in self.images]
        self.n_after = int(observation_space.shape[0]) - n_before - sum(self.sizes)
        self.cnns = nn.ModuleList(_cnn(c) for c, _, _ in self.images)
        with torch.no_grad():
            n_cnn = sum(cnn(torch.zeros(1, *shp)).shape[1] for cnn, shp in zip(self.cnns, self.images))
        self.vector = nn.Sequential(nn.Linear(n_before + self.n_after, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(n_cnn + 128, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feats, k = [], self.n_before
        for cnn, shp, size in zip(self.cnns, self.images, self.sizes):
            feats.append(cnn(obs[:, k: k + size].reshape(-1, *shp)))
            k += size
        rest = torch.cat([obs[:, : self.n_before], obs[:, k:]], dim=1)
        return self.head(torch.cat([*feats, self.vector(rest)], dim=1))
