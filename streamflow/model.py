"""The forecaster: one encoder-decoder LSTM shared by every river.

The encoder reads the past (weather and observed flow), the decoder steps through the next
seven days of forecast weather. Each day gets nine quantiles, predicted as a change from
the last observed flow and ordered by construction, so the bands can never cross.
"""

from __future__ import annotations

import torch
from torch import nn

LOOKBACK, HORIZON = 120, 7
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
MIDDLE = QUANTILES.index(0.50)


class Forecaster(nn.Module):
    def __init__(self, weather: int = 9, facts: int = 22, hidden: int = 96, embedding: int = 12,
                 dropout: float = 0.2):
        super().__init__()
        self.register_buffer("facts_mean", torch.zeros(facts))
        self.register_buffer("facts_std", torch.ones(facts))
        self.embed = nn.Linear(facts, embedding)
        self.encoder = nn.LSTM(weather + 2 + embedding, hidden, batch_first=True)
        self.bridge_h = nn.Linear(hidden, hidden)
        self.bridge_c = nn.Linear(hidden, hidden)
        self.decoder = nn.LSTM(weather + 1 + embedding, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.mix = nn.Linear(hidden, 48)
        self.out = nn.Linear(48, len(QUANTILES))

    def forward(self, past, future, facts, anchor):
        """past (B, 120, 11), future (B, 7, 9), facts (B, 22), anchor (B,) -> (B, 7, 9)."""
        return self.several(past, future[:, None], facts, anchor[:, None], 1)[:, 0]

    def several(self, past, future, facts, anchor, gap: int):
        """Forecasts from several issue days of one long sequence, `gap` days apart.

        The encoder reads the shared past once, so training on seven issue days costs less than
        twice as much as training on one. past (B, 120 + (N - 1) * gap, 11), future (B, N, 7, 9),
        anchor (B, N) -> (B, N, 7, 9).
        """
        issues = future.shape[1]
        static = self.describe(facts)
        joined = torch.cat([past, static[:, None].expand(-1, past.shape[1], -1)], 2)
        state, starts = None, []
        first = past.shape[1] - (issues - 1) * gap
        for part in joined.split([first] + [gap] * (issues - 1), dim=1):
            _, state = self.encoder(part, state)
            starts.append(state)
        h, c = (torch.stack([s[i][0] for s in starts], 1).flatten(0, 1) for i in (0, 1))
        return self.ahead(h, c, future.flatten(0, 1), static.repeat_interleave(issues, 0),
                          anchor.flatten()).unflatten(0, (-1, issues))

    def describe(self, facts):
        """The river's facts squeezed into a few numbers."""
        return torch.tanh(self.embed((facts - self.facts_mean) / self.facts_std))

    def ahead(self, h, c, future, static, anchor):
        """The coming week, from the encoder's memory (h, c) and the coming weather."""
        days = future.shape[1]
        inputs = torch.cat([future, anchor[:, None, None].expand(-1, days, 1), static[:, None].expand(-1, days, -1)], 2)
        states, _ = self.decoder(inputs, (torch.tanh(self.bridge_h(h))[None], self.bridge_c(c)[None]))
        raw = self.out(torch.relu(self.mix(self.dropout(states))))
        middle = anchor[:, None] + raw[..., MIDDLE]
        gaps = nn.functional.softplus(raw)
        up = middle[..., None] + gaps[..., MIDDLE + 1:].cumsum(-1)
        down = middle[..., None] - gaps[..., :MIDDLE].flip(-1).cumsum(-1).flip(-1)
        return torch.cat([down, middle[..., None], up], -1)


def pinball(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean quantile loss over the known targets (NaN = unknown)."""
    known = ~torch.isnan(target)
    levels = predicted.new_tensor(QUANTILES)
    error = torch.nan_to_num(target)[..., None] - predicted
    loss = torch.maximum(levels * error, (levels - 1) * error).mean(-1)
    return (loss * known).sum() / known.sum().clamp(min=1)
