"""Train the forecaster on the training years and keep the weights that do best on validation.

    python -m streamflow.train --seed 1                      # one member, about an hour on a laptop
    python -m streamflow.train --seed 1 --hold-out           # the "rivers it never saw" experiment
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import Dataset, load
from .features import from_z
from .model import HORIZON, LOOKBACK, MIDDLE, Forecaster, pinball
from .paths import DATA

RUNS = DATA / "runs"


def held_out(count: int) -> np.ndarray:
    """Every sixth river (by gauge number, so from every region) for the unseen-river test."""
    mask = np.zeros(count, bool)
    mask[3::6] = True
    return mask


class Windows:
    """Cuts (past, future, facts, anchor, target) batches out of the dataset."""

    def __init__(self, data: Dataset):
        self.inputs = torch.from_numpy(data.inputs)
        self.z = torch.from_numpy(data.z)
        self.facts = torch.from_numpy(data.facts.astype(np.float32))
        self.scale = torch.from_numpy(data.scale.astype(np.float32))
        learn = data.flow[:, data.span("train")]
        self.typical = torch.from_numpy(np.nanstd(learn, axis=1).astype(np.float32))

    def batch(self, river: torch.Tensor, day: torch.Tensor, hide: torch.Tensor | None = None,
              future: torch.Tensor | None = None, last: torch.Tensor | None = None):
        """`day` is the last day with known flow. `hide` drops that many of the latest flows.

        `future` and `last` replace the measured weather of the coming week and of the issue
        day itself, for running on real forecasts.
        """
        past = day[:, None] + torch.arange(-LOOKBACK + 1, 1)
        ahead = day[:, None] + torch.arange(1, HORIZON + 1)
        river_ = river[:, None]
        flow = self.z[river_, past]
        if hide is not None:
            flow = torch.where(torch.arange(LOOKBACK) >= LOOKBACK - hide[:, None], torch.nan, flow)
        known = ~torch.isnan(flow)
        order = torch.where(known, torch.arange(LOOKBACK), -1).max(1).values
        filled = torch.nan_to_num(flow)
        anchor = torch.where(order >= 0, filled.gather(1, order.clamp(min=0)[:, None])[:, 0], 0.0)
        weather = self.inputs[river_, past]
        if last is not None:
            weather[:, -1] = last
        past_inputs = torch.cat([weather, filled[..., None], known[..., None].float()], 2)
        if future is None:
            future = self.inputs[river_, ahead]
        return (past_inputs, future, self.facts[river], anchor), self.z[river_, ahead]


    def long_batch(self, river: torch.Tensor, day: torch.Tensor, hide: torch.Tensor, issues: int, gap: int):
        """Like `batch`, for `issues` issue days per sequence, the last one on `day`."""
        length = LOOKBACK + (issues - 1) * gap
        past = day[:, None] + torch.arange(-length + 1, 1)
        issue = day[:, None] + torch.arange(-(issues - 1), 1) * gap
        ahead = issue[..., None] + torch.arange(1, HORIZON + 1)
        river_ = river[:, None]
        flow = self.z[river_, past]
        flow = torch.where(torch.arange(length) >= length - hide[:, None], torch.nan, flow)
        known = ~torch.isnan(flow)
        filled = torch.nan_to_num(flow)
        order = torch.where(known, torch.arange(length), -1).cummax(1).values[:, LOOKBACK - 1::gap]
        anchor = torch.where(order >= 0, filled.gather(1, order.clamp(min=0)), 0.0)
        past_inputs = torch.cat([self.inputs[river_, past], filled[..., None], known[..., None].float()], 2)
        river_ = river_[..., None]
        return (past_inputs, self.inputs[river_, ahead], self.facts[river], anchor), self.z[river_, ahead]


def flow_error(windows: Windows, river, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error of the median in real flow, in units of each river's spread.

    The quantile loss works in log space, where missing a flood by half costs no more than
    missing a trickle by half. This term makes the big flows count.
    """
    _, mean, spread = windows.scale[river].T
    offset = windows.scale[river][:, 0]
    known = ~torch.isnan(target)
    flow = lambda z: torch.exp(torch.clamp(z, max=8) * spread[:, None] + mean[:, None]) - offset[:, None]  # noqa: E731
    miss = (flow(predicted[..., MIDDLE]) - flow(torch.nan_to_num(target))).abs() / windows.typical[river][:, None]
    return (miss * known).sum() / known.sum().clamp(min=1)


def grid(data: Dataset, period: str, rivers: np.ndarray, every: int = 1):
    """All (river, issue day) pairs whose seven target days lie inside the period."""
    span = data.span(period)
    days = np.arange(span.start - 1, span.stop - HORIZON, every)
    return (torch.from_numpy(np.repeat(rivers, len(days))),
            torch.from_numpy(np.tile(days, len(rivers))))


@torch.no_grad()
def predict(model: Forecaster, windows: Windows, river, day, size: int = 1024, **options) -> np.ndarray:
    model.eval()
    parts = []
    for i in range(0, len(river), size):
        extra = {k: v[i:i + size] for k, v in options.items()}
        batch, _ = windows.batch(river[i:i + size], day[i:i + size], **extra)
        parts.append(model(*batch))
    return torch.cat(parts).numpy()


def validation_scores(data: Dataset, river, day, z: np.ndarray) -> dict:
    """The errors people care about, in real flow: median over rivers for days 1, 3 and 7."""
    river, day = river.numpy(), day.numpy()
    flow = from_z(z[..., MIDDLE], [s[:, None] for s in data.scale[river].T])
    truth = data.flow[river[:, None], day[:, None] + np.arange(1, HORIZON + 1)]
    out = {"nse": [], "relative_error": []}
    for lead in (0, 2, 6):
        nse, relative = [], []
        for r in np.unique(river):
            mine = (river == r) & np.isfinite(truth[:, lead])
            if mine.sum() > 60:
                p, o = flow[mine, lead], truth[mine, lead]
                nse.append(1 - ((p - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())
                relative.append(np.abs(p - o).mean() / o.mean())
        out["nse"].append(round(float(np.median(nse)), 4))
        out["relative_error"].append(round(float(np.median(relative)), 4))
    return out


def train(seed: int, steps: int, hidden: int, out: Path, hold_out: bool, threads: int,
          flow_weight: float = 0.3, dropout: float = 0.2, rate: float = 4e-3, batch_size: int = 128,
          issues: int = 7, gap: int = 10) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    draw = torch.Generator().manual_seed(seed)
    data, began = load(), time.time()
    windows = Windows(data)
    everyone = np.arange(len(data.gauges))
    rivers = everyone[~held_out(len(everyone))] if hold_out else everyone
    pool_river, pool_day = grid(data, "train", rivers)
    reach = pool_day >= LOOKBACK + (issues - 1) * gap  # the first months cannot fill a long sequence
    pool_river, pool_day = pool_river[reach], pool_day[reach]
    check = grid(data, "validation", rivers, every=9)
    truth = windows.z[check[0][:, None], check[1][:, None] + torch.arange(1, HORIZON + 1)]

    model = Forecaster(hidden=hidden, dropout=dropout)
    seen = windows.facts[rivers]
    model.facts_mean, model.facts_std = seen.mean(0), seen.std(0).clamp(min=1e-6)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps, pct_start=0.1)
    best, history, running = float("inf"), [], []
    out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        model.train()
        pick = torch.randint(len(pool_river), (batch_size,), generator=draw)
        # Gauges freeze and fail in real life, so some samples lose their latest flow readings.
        lost = torch.where(torch.rand(batch_size, generator=draw) < 0.15,
                           torch.randint(1, 60, (batch_size,), generator=draw), 0)
        batch, target = windows.long_batch(pool_river[pick], pool_day[pick], lost, issues, gap)
        predicted, target = model.several(*batch, gap).flatten(0, 1), target.flatten(0, 1)
        loss = pinball(predicted, target)
        if flow_weight:
            river = pool_river[pick].repeat_interleave(issues)
            loss = loss + flow_weight * flow_error(windows, river, predicted, target)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        running.append(loss.item())
        if step % 500 == 0 or step == steps:
            z = predict(model, windows, *check)
            score = pinball(torch.from_numpy(z), truth).item()
            real = validation_scores(data, *check, z)
            history.append((step, float(np.mean(running)), score, real))
            running.clear()
            print(f"seed {seed} step {step:5d}  train {history[-1][1]:.5f}  validation {score:.5f}  "
                  f"NSE {real['nse']}  error {real['relative_error']}  {time.time() - began:.0f}s", flush=True)
            if score < best:
                best = score
                torch.save({"weights": model.state_dict(), "hidden": hidden, "seed": seed,
                            "step": step, "validation": score, "hold_out": hold_out}, out)
    report = {"seed": seed, "hidden": hidden, "steps": steps, "flow_weight": flow_weight, "dropout": dropout,
              "rate": rate, "batch_size": batch_size, "issues": issues, "gap": gap, "best_validation": best, "history": history,
              "minutes": (time.time() - began) / 60}
    out.with_suffix(".json").write_text(json.dumps(report))
    return report


def restore(path: Path) -> Forecaster:
    saved = torch.load(path, weights_only=True)
    model = Forecaster(hidden=saved["hidden"])
    model.load_state_dict(saved["weights"])
    return model.eval()


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--steps", type=int, default=9000)
    ask.add_argument("--hidden", type=int, default=128)
    ask.add_argument("--flow-weight", type=float, default=0.3)
    ask.add_argument("--dropout", type=float, default=0.2)
    ask.add_argument("--rate", type=float, default=4e-3)
    ask.add_argument("--batch-size", type=int, default=128)
    ask.add_argument("--issues", type=int, default=7, help="issue days learned from per sequence")
    ask.add_argument("--name", help="file name for an experiment (default: member_SEED)")
    ask.add_argument("--hold-out", action="store_true")
    ask.add_argument("--threads", type=int, default=6)
    given = ask.parse_args()
    name = given.name or f"{'unseen' if given.hold_out else 'member'}_{given.seed}"
    train(given.seed, given.steps, given.hidden, RUNS / f"{name}.pt", given.hold_out, given.threads,
          given.flow_weight, given.dropout, given.rate, given.batch_size, given.issues)


if __name__ == "__main__":
    main()
