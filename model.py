import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(x):
    n = len(x)
    i = torch.arange(n)
    z = F.normalize(x)
    distance = (1 - z @ z.T).clamp_min(0)
    gap = (i[:, None] - i).abs()
    motion = [distance.mean(1), distance.amax(1)]
    for lag in (1, 2, 4, 8, 16):
        before = (i - lag).clamp_min(0)
        after = (i + lag).clamp_max(n - 1)
        motion.extend([distance[i, before], distance[i, after], distance[before, after],
                       distance.masked_fill(gap < lag, 1).amin(1)])
    for limit in (0.0001, 0.01, 0.1):
        similar = distance < limit
        motion.extend([similar.sum(1), similar.float().mean(1)])
    changes = torch.stack(motion, dim=1).clamp_min(1e-6).log()
    return torch.cat([x, x - x.mean(0), changes], dim=1)


class Detector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.projection = nn.Sequential(
            nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25)
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 64, 5, padding=2)
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x, valid):
        h = self.projection(x) * valid.unsqueeze(-1)
        h = h + self.temporal(h.transpose(-1, -2)).transpose(-1, -2)
        return self.head(h).squeeze(-1)

    def normalize(self, x):
        return ((x - self.mean) / self.scale).clamp(-6, 6)


@torch.inference_mode()
def detect(model, trees, x):
    visual = model(model.normalize(x), torch.ones(len(x))).sigmoid().numpy()
    motion = trees.predict(x[:, 1024:].contiguous().numpy(), num_threads=1)
    score = (visual + 2 * motion) / 3
    return np.convolve(np.pad(score, 1, mode='edge'), np.ones(3) / 3, mode='valid') >= 0.35
