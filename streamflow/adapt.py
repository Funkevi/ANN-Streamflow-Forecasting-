"""Move from measured weather to real weather forecasts, then calibrate the bands.

    python -m streamflow.adapt

The members first learn from measured weather, which is always right. Real forecasts are not, and
less so further ahead. Here each member practises on forecasts exactly as they were issued in
water year 2025. Water year 2026 is left alone for testing.

One year holds few storms, and a network soon knows them by heart. Letting all of it train for
1,200 steps made errors on other storms a third worse. So the part that reads the past stays as it
was, and the rest takes a hundred small steps. Whether that helps is measured on other rivers in
other months, so that no storm is on both sides; the same forecasts set the calibration.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from . import infer
from .dataset import Dataset, load
from .download_forecasts import END, FOLDER, START, chosen
from .features import weather_features
from .model import HORIZON, MIDDLE, QUANTILES, pinball
from .sources.openmeteo import archived, archived_days
from .train import RUNS, Windows, predict, restore

STEPS, RATE = 100, 2e-4
PRACTISED = RUNS / "practised.npz"
PRACTISES = ("bridge_h", "bridge_c", "decoder", "mix", "out")


class Archive:
    """Weather for the issue day and the seven days after it, as forecast at the time."""

    def __init__(self, data: Dataset):
        files = {r: FOLDER / f"{data.gauges[r]}.npz" for r in chosen()}
        self.rivers = np.array([r for r, file in files.items() if file.exists()])
        self.first = data.days.get_loc(START)
        self.cube = np.stack([archived_days(archived(0, 0, START, END, files[r])) for r in self.rivers])  # already on disk
        self.data = data

    def samples(self, period: str, rivers: np.ndarray, every: int = 1):
        """(river, day, last, future) tensors for every issue day whose forecast is complete."""
        data, span = self.data, self.data.span(period)
        days = np.arange(span.start - 1, span.stop - HORIZON, every)
        ahead = np.arange(HORIZON + 1)
        out = []
        for r in rivers:
            issue = self.cube[r][days[:, None] - self.first + ahead, ahead]  # (day, 8, 3)
            good = np.isfinite(issue).all((1, 2))
            river, day, issue = int(self.rivers[r]), days[good], issue[good]
            # Snowpack and wetness are known up to the day before the issue day, as in live use.
            pack, wet = data.states[river, day - 1].T
            when = data.days.day_of_year.to_numpy()[day[:, None] + ahead]
            inputs, _ = weather_features(*np.moveaxis(issue, -1, 0), when, data.latitude[river], pack, wet)
            out.append((np.full(len(day), river), day, inputs[:, 0], inputs[:, 1:]))
        return [torch.from_numpy(np.concatenate(part)) for part in zip(*out)]


def halves(count: int) -> tuple[np.ndarray, np.ndarray]:
    everyone = np.arange(count)
    return everyone[::2], everyone[1::2]


@torch.no_grad()
def read(model, windows: Windows, samples) -> list[torch.Tensor]:
    """What the model makes of the past, once per sample: (h, c, future, static, anchor, target)."""
    model.eval()
    parts = []
    for i in range(0, len(samples[0]), 1024):
        river, day, last, future = (s[i:i + 1024] for s in samples)
        (past, future, facts, anchor), target = windows.batch(river, day, last=last, future=future)
        static = model.describe(facts)
        _, (h, c) = model.encoder(torch.cat([past, static[:, None].expand(-1, past.shape[1], -1)], 2))
        parts.append((h[0], c[0], future, static, anchor, target))
    return [torch.cat(p) for p in zip(*parts)]


def tune(model, seen, learn: np.ndarray, seed: int, steps: int = STEPS):
    """A copy of the model that has practised on the samples `learn`."""
    torch.manual_seed(seed)
    model = copy.deepcopy(model)
    for name, weight in model.named_parameters():
        weight.requires_grad_(name.split(".")[0] in PRACTISES)
    weights = [w for w in model.parameters() if w.requires_grad]
    optimiser = torch.optim.AdamW(weights, lr=RATE, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    learn = torch.as_tensor(learn)
    model.train()
    for _ in range(steps):
        *inputs, target = pick(seen, learn)
        loss = pinball(model.ahead(*inputs), target)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimiser.step()
        schedule.step()
    return model.eval()


def pick(seen, learn, size: int = 512):
    rows = learn[torch.randint(len(learn), (size,))]
    return [s[rows] for s in seen]


@torch.no_grad()
def coming(model, inputs) -> np.ndarray:
    return model.ahead(*inputs).numpy()


def folds(data: Dataset, river: np.ndarray, day: np.ndarray, rivers: np.ndarray):
    """(learn, check) rows: other rivers and other months, weeks that cross a month left out."""
    first, last = (data.days[day + k] for k in (1, HORIZON))
    whole, odd = first.month == last.month, first.month % 2 == 1
    half = np.isin(river, rivers[halves(len(rivers))[0]])
    for a in (True, False):
        for b in (True, False):
            yield np.flatnonzero(whole & (half == a) & (odd == b)), np.flatnonzero(whole & (half != a) & (odd != b))


def stretch_factors(z: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per lead day and quantile: the factor that gives the band its promised coverage.

    A one-parameter form of conformal calibration. For an upper quantile q it is the
    q-quantile of (truth - median) / (predicted - median); lower quantiles mirror it.
    """
    factors = np.ones((HORIZON, len(QUANTILES)))
    for lead in range(HORIZON):
        good = np.isfinite(truth[:, lead])
        miss = truth[good, lead] - z[good, lead, MIDDLE]
        for k, level in enumerate(QUANTILES):
            if k != MIDDLE:
                reach = z[good, lead, k] - z[good, lead, MIDDLE]
                factors[lead, k] = np.quantile(miss / reach, level if k > MIDDLE else 1 - level)
    return np.clip(factors, 0.3, 4.0)


def average(models, windows, river, day, **options) -> np.ndarray:
    return np.mean([predict(m, windows, river, day, **options) for m in models], axis=0)


def targets(data: Dataset, river, day) -> np.ndarray:
    return data.z[np.asarray(river)[:, None], np.asarray(day)[:, None] + np.arange(1, HORIZON + 1)]


def main() -> None:
    torch.set_num_threads(6)
    data = load()
    windows, archive = Windows(data), Archive(data)
    before = [restore(p) for p in sorted(RUNS.glob("member_*.pt"))]
    samples = archive.samples("adapt", np.arange(len(archive.rivers)))
    river, day = samples[0].numpy(), samples[1].numpy()
    plain, practised, final = [], [], []
    for seed, model in enumerate(before, 1):
        seen = read(model, windows, samples)
        *inputs, truth = seen
        plain.append(coming(model, inputs))
        checked = np.full_like(plain[-1], np.nan)
        for learn, check in folds(data, river, day, archive.rivers):
            checked[check] = coming(tune(model, seen, learn, seed), [s[check] for s in inputs])
        practised.append(checked)
        final.append(tune(model, seen, np.arange(len(river)), seed))
    z = np.mean(practised, 0)
    use = np.isfinite(z).all((1, 2))
    for name, guess in (("measured-weather model", np.mean(plain, 0)), ("after practice", z)):
        print(f"{name:24s} loss on other rivers in other months {pinball(torch.from_numpy(guess[use]), truth[use]).item():.5f}")
    stretch = stretch_factors(z[use], truth[use].numpy())
    # Each of these forecasts comes from a network that saw neither the river nor the month: overflow.py tunes on them.
    np.savez(PRACTISED, river=river[use], day=day[use], z=infer.apply_stretch(z[use], stretch))
    for i, model in enumerate(final, 1):
        torch.save({"weights": model.state_dict(), "hidden": model.encoder.hidden_size}, RUNS / f"adapted_{i}.pt")
    infer.pack(final, stretch)
    infer.export_web()
    print("stretch, day 1:", stretch[0].round(2), "\nstretch, day 7:", stretch[-1].round(2))
    print(f"saved {infer.FILE.name}: {len(final)} members, practised on {len(river):,} forecasts for {len(archive.rivers)} rivers")


if __name__ == "__main__":
    main()
