"""CollisionNet-style supervised baseline (after Heo et al., IEEE RA-L 4(2):740-746, 2019).

A causal, dilated 1D convolutional network reads raw joint signals (torque, position, velocity for
every joint) and outputs a per-sample fault logit. It is trained *supervised*: it needs labelled
fault runs, which the physics-informed detectors never see. Following the original and its
extension (Kim et al., Sensors 2021), there are seven causal convolutions with kernel 3 and doubling
dilation, then three per-sample fully connected layers; collision samples are labelled for 0.2 s
after contact. Channel widths are reduced (32-64 instead of 128-512) so the network trains on a
CPU; its receptive field (255 samples, 0.51 s at 500 Hz) covers every fault transient here.

The published hyper-parameters beyond these are not all public, so this is a faithful
reimplementation of the approach, not a copy of the authors' code.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # optional dependency: the benchmark skips this baseline without it
    torch = None
    nn = None

from ml.fault_detection import DT

COLLISION_LABEL_S = 0.2
WARMUP = 100
RECEPTIVE = 255


def features(run, plan=True) -> np.ndarray:
    """Raw joint signals, time-first: commanded torque, measured position and velocity (18 channels,
    as in the original). With plan=True (default) also the planned position, velocity and acceleration
    and the tracking error (42 channels): information the controller has, which only helps the network."""
    x = [run.tau, run.q, run.qd]
    if plan:
        qd_des = np.gradient(run.q_des, DT, axis=0)
        x += [run.q_des, qd_des, run.qdd_des, run.q_des - run.q]
    return np.concatenate(x, axis=-1).astype(np.float32)


def labels(run) -> np.ndarray:
    """Per-sample fault labels (T, N): collisions for 0.2 s after contact, persistent faults from onset."""
    t = np.arange(run.tau.shape[0])[:, None] * DT
    on = np.nan_to_num(run.onset, nan=np.inf)[None, :]
    y = t >= on
    coll = (run.fault == "collision")[None, :]
    y = np.where(coll, y & (t < on + COLLISION_LABEL_S), y)
    return y.astype(np.float32)


if torch is not None:
    class _CausalConv(nn.Module):
        def __init__(self, c_in, c_out, dilation):
            super().__init__()
            self.pad = 2 * dilation
            self.conv = nn.Conv1d(c_in, c_out, 3, dilation=dilation)

        def forward(self, x):
            return self.conv(nn.functional.pad(x, (self.pad, 0)))

    class _Net(nn.Module):
        def __init__(self, c_in=18, width=(32, 32, 64, 64, 64, 64, 64)):
            super().__init__()
            layers, c = [], c_in
            for k, w in enumerate(width):
                layers += [_CausalConv(c, w, 2 ** k), nn.ReLU()]
                c = w
            self.conv = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Conv1d(c, 64, 1), nn.ReLU(), nn.Conv1d(64, 32, 1), nn.ReLU(),
                                      nn.Conv1d(32, 1, 1))

        def forward(self, x):                      # (B, C, T) -> (B, T)
            return self.head(self.conv(x))[:, 0]


class CollisionNet:
    """Supervised causal dilated CNN detector. fit(X, y) with X (T, N, 18), y (T, N)."""

    def __init__(self, epochs=None, steps=1500, crop=1024, batch=16, lr=1e-3, seed=0, threads=2, plan=True):
        """Training length is a fixed number of gradient steps (so data size and compute are not
        confounded) unless `epochs` is given."""
        if torch is None:
            raise ImportError("CollisionNet needs PyTorch: pip install torch --index-url "
                              "https://download.pytorch.org/whl/cpu")
        self.epochs, self.crop, self.batch, self.lr, self.seed, self.threads = epochs, crop, batch, lr, seed, threads
        self.plan, self.steps = plan, steps

    def fit(self, X, y, verbose=False):
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        rng = np.random.default_rng(self.seed)
        X = np.ascontiguousarray(X.transpose(1, 2, 0))            # (N, C, T)
        y = np.ascontiguousarray(y.T)                              # (N, T)
        self.mu = X[:, :, WARMUP:].mean((0, 2), keepdims=True)
        self.sd = X[:, :, WARMUP:].std((0, 2), keepdims=True) + 1e-6
        X = (X - self.mu) / self.sd
        n, _, T = X.shape
        order = rng.permutation(n)
        n_val = max(1, n // 7)
        val, tr = order[:n_val], order[n_val:]
        epochs = self.epochs or int(np.ceil(self.steps / np.ceil(len(tr) / self.batch)))
        pos_frac = y[tr, WARMUP:].mean()
        pos_weight = torch.tensor(min(10.0, (1 - pos_frac) / max(pos_frac, 1e-6)))
        net = _Net(X.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        onset_idx = [np.flatnonzero(y[i]) for i in range(n)]
        Xv, yv = torch.from_numpy(X[val]), torch.from_numpy(y[val])
        best, best_state = np.inf, None
        for ep in range(epochs):
            net.train()
            perm = rng.permutation(tr)
            for b in range(0, len(perm), self.batch):
                ids = perm[b:b + self.batch]
                starts = []
                for i in ids:   # crops that contain the fault onset most of the time, else random
                    if len(onset_idx[i]) and rng.random() < 0.7:
                        o = onset_idx[i][0]
                        starts.append(int(np.clip(o - rng.integers(64, self.crop - 64), WARMUP, T - self.crop)))
                    else:
                        starts.append(int(rng.integers(WARMUP, T - self.crop + 1)))
                xb = torch.from_numpy(np.stack([X[i, :, s:s + self.crop] for i, s in zip(ids, starts)]))
                yb = torch.from_numpy(np.stack([y[i, s:s + self.crop] for i, s in zip(ids, starts)]))
                loss = loss_fn(net(xb)[:, RECEPTIVE:], yb[:, RECEPTIVE:])     # skip the zero-padded receptive field
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                vl = float(loss_fn(net(Xv)[:, WARMUP:], yv[:, WARMUP:]))
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
            if verbose:
                print(f"    epoch {ep + 1}/{epochs} val loss {vl:.4f}")
        net.load_state_dict(best_state)
        self.net, self.val_loss = net.eval(), best
        return self

    def logits(self, X, batch=64) -> np.ndarray:
        """Per-sample logits, time-first (T, N)."""
        torch.set_num_threads(self.threads)
        X = (X.transpose(1, 2, 0) - self.mu) / self.sd
        out = []
        with torch.no_grad():
            for b in range(0, len(X), batch):
                out.append(self.net(torch.from_numpy(np.ascontiguousarray(X[b:b + batch], dtype=np.float32))).numpy())
        return np.concatenate(out).T

    def residual(self, run) -> np.ndarray:
        """Non-negative score shaped like a residual (T, N, 1): softplus of the logit."""
        s = np.logaddexp(0.0, self.logits(features(run, self.plan)))
        s[:RECEPTIVE + WARMUP] = 0.0      # history still filling (zero padding); every fault starts >= 1.5 s
        return s[..., None]
