"""LSTM model of the momentum observer's normal output (after Lim, Kim, Park, ICRA 2021).

Lim et al. learn the observer's output in free motion, its "model uncertainty" (friction and
modelling error), with an LSTM that reads a short history of joint position and velocity. At run
time the prediction is subtracted from the observer, leaving the external torque. It is trained on
collision-free data only, like this project's gradient-boosted residual model (LearnedResidual),
so it is the closest published alternative to it.

Differences from the paper, all stated in the README:
* the paper slides a 100-step window (1 s at 100 Hz); here the LSTM runs causally over the whole
  run at 500 Hz and is trained on 1 s crops (500 steps), which gives it at least as much history;
* inputs are q, q_dot, q_dot one step earlier (as in the paper) plus the planned acceleration and
  tanh(q_dot / 0.02), which the gradient-boosted model also gets. A tuning sweep on validation arms
  (not test arms) found the friction-shaped tanh feature cut the LSTM's error by about 30%, while a
  wider network (128 units) did not help, so the baseline gets it: both models see the same inputs;
* it is trained across a fleet of arms, not on one unit.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

WARMUP = 100


def features(run) -> np.ndarray:
    """(T, N, 5 * joints): q, q_dot, q_dot one step earlier, planned q_ddot, tanh(q_dot / 0.02)."""
    qd_prev = np.concatenate([run.qd[:1], run.qd[:-1]], 0)
    return np.concatenate([run.q, run.qd, qd_prev, run.qdd_des, np.tanh(run.qd / 0.02)], axis=-1).astype(np.float32)


if torch is not None:
    class _Net(nn.Module):
        def __init__(self, n_in, n_out, hidden=64, layers=2):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True)
            self.out = nn.Linear(hidden, n_out)

        def forward(self, x):                   # (B, T, F) -> (B, T, n_out)
            return self.out(self.lstm(x)[0])


class ObserverLSTM:
    """fit(X (T, N, F), Y (T, N, joints)) on fault-free runs; predict(X) -> (T, N, joints)."""

    def __init__(self, steps=3000, crop=500, batch=32, lr=2e-3, hidden=64, seed=0, threads=2):
        if torch is None:
            raise ImportError("ObserverLSTM needs PyTorch: pip install torch --index-url "
                              "https://download.pytorch.org/whl/cpu")
        self.steps, self.crop, self.batch, self.lr = steps, crop, batch, lr
        self.hidden, self.seed, self.threads = hidden, seed, threads

    def fit(self, X, Y):
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        rng = np.random.default_rng(self.seed)
        X = np.ascontiguousarray(X.transpose(1, 0, 2))          # (N, T, F)
        Y = np.ascontiguousarray(Y.transpose(1, 0, 2)).astype(np.float32)
        self.mx, self.sx = X[:, WARMUP:].mean((0, 1)), X[:, WARMUP:].std((0, 1)) + 1e-6
        self.my, self.sy = Y[:, WARMUP:].mean((0, 1)), Y[:, WARMUP:].std((0, 1)) + 1e-6
        X, Y = (X - self.mx) / self.sx, (Y - self.my) / self.sy
        n, T, _ = X.shape
        order = rng.permutation(n)
        n_val = max(1, n // 8)
        val, tr = order[:n_val], order[n_val:]
        net = _Net(X.shape[-1], Y.shape[-1], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        Xv, Yv = torch.from_numpy(X[val]), torch.from_numpy(Y[val])
        best, best_state = np.inf, None
        burn = 50                                                # let the state settle inside each crop
        for step in range(self.steps):
            net.train()
            ids = rng.choice(tr, self.batch)
            st = rng.integers(WARMUP, T - self.crop + 1, self.batch)
            xb = torch.from_numpy(np.stack([X[i, s:s + self.crop] for i, s in zip(ids, st)]))
            yb = torch.from_numpy(np.stack([Y[i, s:s + self.crop] for i, s in zip(ids, st)]))
            loss = ((net(xb)[:, burn:] - yb[:, burn:]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 250 == 0 or step + 1 == self.steps:
                net.eval()
                with torch.no_grad():
                    vl = float(((net(Xv)[:, WARMUP:] - Yv[:, WARMUP:]) ** 2).mean())
                if vl < best:
                    best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        self.net, self.val_loss = net.eval(), best
        return self

    def predict(self, X, batch=100) -> np.ndarray:
        torch.set_num_threads(self.threads)
        X = (X.transpose(1, 0, 2) - self.mx) / self.sx
        out = []
        with torch.no_grad():
            for b in range(0, len(X), batch):
                out.append(self.net(torch.from_numpy(np.ascontiguousarray(X[b:b + batch], dtype=np.float32))).numpy())
        return (np.concatenate(out) * self.sy + self.my).transpose(1, 0, 2)
