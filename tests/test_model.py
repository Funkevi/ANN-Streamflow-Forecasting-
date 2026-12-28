"""The model: no peeking at the future, honest calibration, and NumPy agreeing with PyTorch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from streamflow import infer  # noqa: E402
from streamflow.adapt import stretch_factors  # noqa: E402
from streamflow.evaluate import alarms, kge, nse  # noqa: E402
from streamflow.model import HORIZON, LOOKBACK, QUANTILES, Forecaster, pinball  # noqa: E402
from streamflow.train import Windows, held_out  # noqa: E402


class Small:
    """A tiny made-up dataset, only to test the plumbing."""

    def __init__(self, days=400):
        draw = np.random.default_rng(1)
        self.inputs = draw.normal(size=(3, days, 9)).astype(np.float32)
        self.z = draw.normal(size=(3, days)).astype(np.float32)
        self.flow = np.exp(self.z)
        self.facts = draw.normal(size=(3, 22))
        self.scale = np.tile([0.01, 0.0, 1.0], (3, 1))

    def span(self, period):
        return slice(0, 300)


def test_the_model_never_sees_future_flow():
    data, river, day = Small(), torch.tensor([0, 1, 2]), torch.tensor([200, 250, 300])
    (before, _), = [Windows(data).batch(river, day)]
    changed = Small()
    for r, d in zip(river, day):
        changed.z[r, d + 1:] = 99
    (after, target), = [Windows(changed).batch(river, day)]
    for a, b in zip(before, after):
        assert torch.equal(a, b)
    assert (target == 99).all(), "only the target may change"


def test_many_issue_days_in_one_pass_equal_separate_forecasts():
    windows, river, day = Windows(Small()), torch.tensor([0, 2]), torch.tensor([200, 260])
    model = Forecaster(hidden=16).eval()
    batch, target = windows.long_batch(river, day, torch.tensor([0, 5]), 4, 10)
    with torch.no_grad():
        together = model.several(*batch, 10)
        (past, *rest), last_target = windows.batch(river, day, hide=torch.tensor([0, 5]))
        alone, first_target = windows.batch(river, day - 30)
        # The first issue day has exactly the usual 120 days behind it.
        assert torch.allclose(together[:, 0], model(*alone), atol=1e-5)
    assert torch.equal(target[:, 0], first_target) and torch.equal(target[:, -1], last_target)
    assert torch.equal(batch[0][:, -LOOKBACK:], past) and torch.equal(batch[3][:, -1], rest[-1])


def test_training_on_many_issue_days_does_not_leak():
    data, changed = Small(), Small()
    changed.z[1, 231:] = 99  # everything after the second of four issue days (220, 230, 240, 250)
    model, none = Forecaster(hidden=16).eval(), torch.tensor([0])
    with torch.no_grad():
        before, after = (model.several(*Windows(d).long_batch(torch.tensor([1]), torch.tensor([250]), none, 4, 10)[0], 10)
                         for d in (data, changed))
    assert torch.equal(before[:, :2], after[:, :2]) and not torch.equal(before[:, 2], after[:, 2])


def test_hidden_readings_are_marked_missing():
    windows = Windows(Small())
    (past, _, _, anchor), _ = windows.batch(torch.tensor([1]), torch.tensor([200]), hide=torch.tensor([10]))
    assert (past[0, -10:, 9:] == 0).all() and (past[0, :-10, 10] == 1).all()
    assert anchor[0] == windows.z[1, 190]


def test_quantiles_never_cross_and_numpy_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    models = [Forecaster(hidden=32).eval() for _ in range(2)]
    inputs = (torch.randn(40, LOOKBACK, 11), torch.randn(40, HORIZON, 9), torch.randn(40, 22), torch.randn(40))
    with torch.no_grad():
        expected = torch.stack([m(*inputs) for m in models]).mean(0).numpy()
    infer.pack(models, np.ones((HORIZON, len(QUANTILES))), tmp_path / "m.npz")
    got = infer.Ensemble(tmp_path / "m.npz")(*(x.numpy() for x in inputs))
    assert (np.diff(got, axis=-1) > 0).all()
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_calibration_repairs_overconfident_bands():
    draw = np.random.default_rng(3)
    truth = draw.normal(size=(20000, HORIZON))
    normal = np.array([-2.326, -1.645, -1.282, -0.674, 0, 0.674, 1.282, 1.645, 2.326])
    narrow = np.tile(normal * 0.5, (20000, HORIZON, 1))
    fixed = infer.apply_stretch(narrow, stretch_factors(narrow, truth))
    inside = lambda z: ((truth >= z[..., 1]) & (truth <= z[..., 7])).mean()  # noqa: E731
    assert inside(narrow) < 0.65 and inside(fixed) == pytest.approx(0.9, abs=0.01)


def test_loss_ignores_missing_targets():
    guess = torch.zeros(1, HORIZON, len(QUANTILES))
    target = torch.full((1, HORIZON), float("nan"))
    target[0, 0] = 1.0
    assert pinball(guess, target).item() == pytest.approx(np.mean(QUANTILES), abs=1e-6)


def test_scores():
    seen = np.array([1.0, 2, 3, 10])
    assert nse(seen, seen) == 1 and kge(seen, seen) == pytest.approx(1)
    assert nse(np.full(4, seen.mean()), seen) == pytest.approx(0)
    said = np.array([0.9, 0.9, 0.1, 0.1])
    row = alarms(said, np.array([True, False, True, False]), np.ones(4, bool), 0.5)
    assert row == {"events": 2, "detected": 0.5, "false_alarms": 0.5, "csi": pytest.approx(1 / 3)}


def test_unseen_rivers_are_a_sixth():
    assert held_out(120).sum() == 20
