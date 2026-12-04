import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml import collisionnet as cn  # noqa: E402
from ml.fault_detection import DT  # noqa: E402


class _Run:
    def __init__(self, T=1500, N=6, seed=0):
        rng = np.random.default_rng(seed)
        self.tau, self.q, self.qd, self.q_des, self.qdd_des = (rng.normal(size=(T, N, 6)) for _ in range(5))
        self.fault = np.array(["none", "collision", "payload", "none", "wear", "actuator"][:N])
        self.onset = np.where(self.fault == "none", np.nan, 1.0)
        for n in range(N):      # a learnable signature: a torque step on joint 0 after onset
            if self.fault[n] != "none":
                end = int((1.0 + (0.2 if self.fault[n] == "collision" else 10)) / DT)
                self.tau[int(1.0 / DT):end, n, 0] += 4.0


def test_labels_collision_window_and_persistent_faults():
    run = _Run()
    y = cn.labels(run)
    t = np.arange(y.shape[0]) * DT
    assert y[:, 0].sum() == 0 and y[:, 3].sum() == 0
    assert np.isclose(y[:, 1].sum() * DT, cn.COLLISION_LABEL_S, atol=2 * DT)
    assert y[:, 2][t >= 1.0].all() and not y[:, 2][t < 1.0].any()


def test_network_is_causal():
    net = cn._Net(42)
    x = torch.randn(1, 42, 400)
    x2 = x.clone()
    x2[..., 300:] += 5.0
    with torch.no_grad():
        a, b = net(x), net(x2)
    assert torch.allclose(a[:, :300], b[:, :300]) and not torch.allclose(a[:, 300:], b[:, 300:])


def test_fit_separates_faulty_from_normal():
    runs = [_Run(seed=s) for s in range(4)]
    X = np.concatenate([cn.features(r) for r in runs], 1)
    y = np.concatenate([cn.labels(r) for r in runs], 1)
    model = cn.CollisionNet(steps=300, crop=512, batch=8, threads=1).fit(X, y)
    r = model.residual(_Run(seed=9))
    assert r.shape == (1500, 6, 1) and (r >= 0).all()
    peak = r[:, :, 0].max(0)
    assert peak[[1, 2, 4, 5]].min() > peak[[0, 3]].max()


def test_feature_channels():
    run = _Run(T=50, N=2)
    assert cn.features(run, plan=False).shape == (50, 2, 18)
    assert cn.features(run).shape == (50, 2, 42)


def test_observer_lstm_learns_a_smooth_function_of_state():
    from ml import observer_lstm as ol
    rng = np.random.default_rng(0)
    run = _Run(T=800, N=6)
    run.qd = np.cumsum(rng.normal(0, 0.05, run.qd.shape), 0)          # smooth velocities
    run.q = np.cumsum(run.qd, 0) * 0.002
    target = (0.5 * np.tanh(run.qd / 0.02) + 0.3 * run.qd).astype(np.float32)   # friction-like
    m = ol.ObserverLSTM(steps=300, crop=200, batch=8, threads=1).fit(ol.features(run), target)
    pred = m.predict(ol.features(run))
    assert pred.shape == target.shape
    assert np.sqrt(((pred - target)[100:] ** 2).mean()) < 0.5 * target[100:].std()
