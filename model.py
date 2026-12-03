"""MRET as specified by the manuscript's attention equations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoid(times, frequencies):
    phase = times[..., None] * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


class MRET(nn.Module):
    def __init__(self, classes, input_dim=288, embed=128, slots=144, heads=4,
                 self_layers=2, spatial_bands=16):
        super().__init__()
        if embed % 2 or embed % heads:
            raise ValueError("embed must be even and divisible by heads")
        self.initial = nn.Parameter(torch.randn(slots, embed) * 0.02)
        self.register_buffer("time_freq", 10000 ** (-torch.arange(0, embed, 2) / embed))
        self.register_buffer("space_freq", math.pi * (2.0 ** torch.arange(spatial_bands)))
        self.tokens = nn.Sequential(nn.Linear(input_dim + spatial_bands * 4, embed),
                                    nn.GELU(), nn.Linear(embed, embed))
        self.decay = nn.Sequential(nn.Linear(embed, embed), nn.GELU(), nn.Linear(embed, embed))
        self.time_scale = nn.Parameter(torch.tensor(0.1))
        self.cross = nn.MultiheadAttention(embed, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(embed)
        self.attention = nn.ModuleList(nn.MultiheadAttention(embed, heads, batch_first=True)
                                       for _ in range(self_layers))
        self.norm = nn.ModuleList(nn.LayerNorm(embed) for _ in range(self_layers))
        self.score = nn.Sequential(nn.Linear(embed, embed), nn.Tanh(), nn.Linear(embed, 1))
        self.classifier = nn.Sequential(nn.Linear(embed, embed), nn.GELU(), nn.Linear(embed, classes))

    def forward(self, sequence):
        memory = self.initial.unsqueeze(0)
        for window in sequence:
            tokens, coordinates, interval, timestamp = window
            position = sinusoid(coordinates, self.space_freq).flatten(1)
            tokens = self.tokens(torch.cat((tokens, position), dim=-1))
            time = tokens.new_tensor(timestamp)
            tokens = (tokens + self.time_scale * sinusoid(time, self.time_freq)).unsqueeze(0)
            gamma = F.softplus(self.decay(memory)).mean(dim=1, keepdim=True)
            query = memory * torch.exp(-gamma * interval)
            memory = self.cross_norm(query + self.cross(query, tokens, tokens,
                                                        need_weights=False)[0])
            for attention, norm in zip(self.attention, self.norm):
                memory = norm(memory + attention(memory, memory, memory, need_weights=False)[0])
        weights = self.score(memory).softmax(dim=1)
        return self.classifier((weights * memory).sum(dim=1)).squeeze(0)
