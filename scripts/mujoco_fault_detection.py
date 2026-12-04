"""Independent validation of the fault-detection study on MuJoCo-simulated UR5e arms.

    python scripts/mujoco_fault_detection.py              # ~30 min on CPU (3,600 simulated arms)
    python scripts/mujoco_fault_detection.py --small      # ~5 min, 5x fewer arms
    python scripts/mujoco_fault_detection.py --plot-only  # redraw the figure from the saved JSON
    python scripts/mujoco_fault_detection.py --robot panda  # same study on the 7-DOF Franka Panda
    python scripts/mujoco_fault_detection.py --strict      # 6,000 fault-free test arms: matched budgets down to 0.1%

Same detectors and protocol as scripts/fault_detection.py (scales on one held-out set of arms,
thresholds on another, 1% false-alarm target, fusion tuned on calibration arms), but the plant is
MuJoCo running the published UR5e model, and every arm differs from it in ways the detectors don't
know. Adds two physics-free baselines from the data-driven literature and bootstrap 95% CIs:

  blackbox  learned inverse dynamics with no physics: gradient boosting predicts joint torque from
            (sin q, cos q, q_dot, planned q_ddot); the residual tau - prediction raises the alarm
  iforest   Isolation Forest anomaly score on raw joint signals (q, q_dot, tau, planned q_ddot)

and a supervised deep-learning baseline from the collision-detection literature:

  collisionnet      CollisionNet-style causal dilated CNN (Heo et al., RA-L 2019) on raw joint
                    torque, position and velocity, trained on labelled collisions, as published
  collisionnet_all  the same network trained on labelled examples of all four fault types: an
                    upper bound for a supervised detector, which needs fault data the others never see

and the closest published alternative to the learned residual model:

  lstm_kf           an LSTM learns the observer's normal output from fault-free arms and is
                    subtracted from it (Lim, Kim, Park, ICRA 2021), on Kalman-filtered signals

Streaming: arms are simulated, filtered and scored in chunks, keeping only per-run statistics, so
memory stays flat however many arms are evaluated.

Every set of arms has its own seeds: no arm used for fitting, scaling or thresholds reappears in test.
The CollisionNet baselines need PyTorch (CPU build is enough); without it they are skipped.

Writes results/mujoco_fault_detection.json and results/mujoco_fault_detection.png.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from ml.fault_detection import (DT, FAULTS, LearnedResidual, debounce, diagnosis_features, kalman_velocity,  # noqa: E402
                                momentum_observer, naive_residual, residual_features, score_series)
from ml.mujoco_fleet import ROBOTS, T_RUN, MujocoDynamics, simulate_ur_fleet  # noqa: E402
from ml import collisionnet as cn  # noqa: E402
from ml import observer_lstm as olstm  # noqa: E402

FA = 0.01
BOOT = 1000
CHUNK = 200
ROBOT = ROBOTS[sys.argv[sys.argv.index("--robot") + 1] if "--robot" in sys.argv else "ur5e"]
D = ROBOT.dof
STRICT = "--strict" in sys.argv
STEM = "mujoco_fault_detection" + ("" if ROBOT.name == "ur5e" else f"_{ROBOT.name}") + ("_strict" if STRICT else "")
BUDGETS = (0.01, 0.003, 0.001) if STRICT else (0.01,)   # false alarms per 6 s run; 0.001 = 0.6 per hour of motion
OUT = ROOT / "results" / f"{STEM}.json"
LABEL = {"ur5e": "UR5e", "panda": "Franka Panda"}[ROBOT.name]
SCALE = (float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv
         else 0.2 if "--small" in sys.argv else 1.0)
SIZES = {k: max(8, int(v * SCALE)) for k, v in
         {"train_normal": 200, "val_normal": 200, "cal_normal": 400, "diag_per_fault": 60,
          "test_normal": 6000 if STRICT else 1000, "test_per_fault": 400, "cn_train_per_fault": 160}.items()}
PHYS = ["naive", "observer", "learned", "naive_kf", "observer_kf", "learned_kf"]
BASELINES = ["blackbox", "iforest"] + (["collisionnet", "collisionnet_all", "lstm_kf"] if cn.torch is not None else [])
# Chunk seeds per set (each chunk adds k = 0, 200, ...; unit parameters use seed + 10,000). Ranges are disjoint.
SEED = {"tune": 900, "train": 1000, "val": 2000, "diag": 3000, "test": 200_000 if STRICT else 4000, "cn_train": 8000,
        "cal": 20000}
assert SIZES["test_normal"] + 4 * SIZES["test_per_fault"] < 10_000     # no chunk seed reaches its own set's unit seeds


def _seeds_used():
    n = {"tune": 16, "train": SIZES["train_normal"], "val": SIZES["val_normal"], "diag": 4 * SIZES["diag_per_fault"],
         "test": SIZES["test_normal"] + 4 * SIZES["test_per_fault"], "cn_train": 4 * SIZES["cn_train_per_fault"],
         "cal": SIZES["cal_normal"]}
    single = {"tune", "train"}   # simulated in one call, not in chunks
    out = {}
    for name, base in SEED.items():
        ks = [0] if name in single else range(0, n[name], CHUNK)
        out[name] = {base + k for k in ks} | {base + k + 10_000 for k in ks}
    return out


_used = _seeds_used()
assert all(not (_used[a] & _used[b]) for a in _used for b in _used if a < b), "seed ranges overlap between sets"
FUSIONS = {"fused": ("learned", "naive"), "fused_kf": ("learned_kf", "naive_kf")}


def chunks(labels, seed):
    """Simulate a labelled set in chunks of arms (each chunk its own seed)."""
    for k in range(0, len(labels), CHUNK):
        yield simulate_ur_fleet(len(labels[k:k + CHUNK]), labels[k:k + CHUNK], seed=seed + k, robot=ROBOT)


def bb_features(run):
    return np.concatenate([np.sin(run.q), np.cos(run.q), run.qd, run.qdd_des], axis=-1)


def if_features(run):
    return np.concatenate([run.q, run.qd, run.tau, run.qdd_des], axis=-1)


def run_benchmark():
    t0 = time.time()
    dyn = MujocoDynamics(robot=ROBOT)

    # -------------------------------------------------------------- Kalman filter tuned for this arm
    tune = simulate_ur_fleet(16, seed=SEED["tune"], robot=ROBOT)
    grid = [0.03, 0.1, 0.3, 1.0, 3.0]
    rmse = np.array([np.sqrt(((kalman_velocity(tune, s).qd - tune.qd_true)[100:] ** 2).mean((0, 1))) for s in grid])
    sigma_a = np.array(grid)[rmse.argmin(0)]
    kf = lambda r: kalman_velocity(r, sigma_a)  # noqa: E731
    print(f"Kalman sigma_a {sigma_a}")

    # -------------------------------------------------------------- fit learned models on fault-free arms
    train = simulate_ur_fleet(SIZES["train_normal"], seed=SEED["train"], robot=ROBOT)
    train_kf = kf(train)
    learned = LearnedResidual().fit(residual_features(train), momentum_observer(train, dyn))
    obs_train_kf = momentum_observer(train_kf, dyn)
    learned_kf = LearnedResidual().fit(residual_features(train_kf), obs_train_kf)
    lstm_kf = None
    if olstm.torch is not None:
        lstm_kf = olstm.ObserverLSTM(steps=3000).fit(olstm.features(train_kf), obs_train_kf)
        print(f"  lstm_kf: val loss {lstm_kf.val_loss:.4f} at {time.time() - t0:.0f} s")
    del obs_train_kf
    rng = np.random.default_rng(0)
    X, Y = bb_features(train)[100:].reshape(-1, 4 * D), train.tau[100:].reshape(-1, D)
    idx = rng.choice(len(X), min(300_000, len(X)), replace=False)
    blackbox = [HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, random_state=0).fit(X[idx], Y[idx, j])
                for j in range(D)]
    Xi = if_features(train)[100:].reshape(-1, 4 * D)
    mu, sd = Xi.mean(0), Xi.std(0) + 1e-9
    iforest = IsolationForest(n_estimators=200, max_samples=4096, random_state=0).fit(
        ((Xi - mu) / sd)[rng.choice(len(Xi), min(200_000, len(Xi)), replace=False)])
    nets = {}
    if cn.torch is not None:   # supervised baseline: normal training arms + labelled fault arms
        cn_runs = list(chunks([f for f in FAULTS for _ in range(SIZES["cn_train_per_fault"])], SEED["cn_train"]))
        Xf = np.concatenate([cn.features(r) for r in cn_runs], 1)
        yf = np.concatenate([cn.labels(r) for r in cn_runs], 1)
        ff = np.concatenate([r.fault for r in cn_runs])
        Xn, yn = cn.features(train), cn.labels(train)
        coll = ff == "collision"
        for name, keep in (("collisionnet", coll), ("collisionnet_all", np.ones_like(coll))):
            X_, y_ = np.concatenate([Xn, Xf[:, keep]], 1), np.concatenate([yn, yf[:, keep]], 1)
            nets[name] = cn.CollisionNet(steps=3000).fit(X_, y_)
            print(f"  {name}: {X_.shape[1]} training arms, val loss {nets[name].val_loss:.4f} at {time.time() - t0:.0f} s")
        del cn_runs, Xf, yf, Xn, yn, X_, y_
    del train, train_kf, X, Y, Xi
    print(f"models fitted at {time.time() - t0:.0f} s")

    def residuals(run):
        k = kf(run)
        r = {"naive": naive_residual(run, dyn), "observer": momentum_observer(run, dyn),
             "naive_kf": naive_residual(k, dyn), "observer_kf": momentum_observer(k, dyn)}
        r["learned"] = r["observer"] - learned.predict(residual_features(run))
        r["learned_kf"] = r["observer_kf"] - learned_kf.predict(residual_features(k))
        if lstm_kf is not None:
            r["lstm_kf"] = r["observer_kf"] - lstm_kf.predict(olstm.features(k))
        f = bb_features(run)
        pred = np.stack([m.predict(f.reshape(-1, 4 * D)) for m in blackbox], -1).reshape(run.tau.shape)
        r["blackbox"] = run.tau - pred
        a = -iforest.score_samples(((if_features(run) - mu) / sd).reshape(-1, 4 * D)).reshape(run.tau.shape[:2])
        kern = np.ones(13) / 13                                                          # 25 ms moving average
        a = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 0, a)
        r["iforest"] = (a - np.median(a))[..., None]
        for name, net in nets.items():
            r[name] = net.residual(run)
        return r

    # -------------------------------------------------------------- scales from validation arms
    val = {d: [] for d in PHYS + BASELINES}
    for run in chunks(["none"] * SIZES["val_normal"], SEED["val"]):
        for d, v in residuals(run).items():
            val[d].append(np.abs(v[100:]).reshape(-1, v.shape[-1]))
    scale = {d: np.percentile(np.concatenate(v), 99, axis=0) for d, v in val.items()}
    del val
    print(f"scales at {time.time() - t0:.0f} s")

    def scores(run):
        return {d: debounce(score_series(v, scale[d])) for d, v in residuals(run).items()}

    # -------------------------------------------------------------- thresholds from calibration arms
    cal = {d: [] for d in PHYS + BASELINES}
    for run in chunks(["none"] * SIZES["cal_normal"], SEED["cal"]):
        for d, s in scores(run).items():
            cal[d].append(s.max(0))
    cal = {d: np.concatenate(v) for d, v in cal.items()}
    thr = {d: float(np.quantile(cal[d], 1 - FA)) for d in cal}
    fuse_fa = {}
    for name, (a, b) in FUSIONS.items():
        ok = [f for f in np.linspace(0.0, FA, 51)
              if (np.maximum(cal[a] / np.quantile(cal[a], 1 - f), cal[b] / np.quantile(cal[b], 1 - f)) > 1).mean()
              <= FA + 1e-9]
        fuse_fa[name] = max(ok)
    fuse_thr = {name: {d: float(np.quantile(cal[d], 1 - fuse_fa[name])) for d in FUSIONS[name]} for name in FUSIONS}
    print(f"thresholds at {time.time() - t0:.0f} s")

    def per_run(run):
        """Per-run statistics for every detector: run maximum (normalised by its threshold) and first alarm."""
        s = scores(run)
        for name, (a, b) in FUSIONS.items():
            s[name] = np.maximum(s[a] / fuse_thr[name][a], s[b] / fuse_thr[name][b])
        out = {}
        for d, v in s.items():
            th = 1.0 if d in FUSIONS else thr[d]
            over = v > th
            out[d] = (v.max(0) / th, np.where(over.any(0), over.argmax(0), -1))
        return out, s

    # -------------------------------------------------------------- diagnosis training arms
    diag_X, diag_y = [], []
    for run in chunks([f for f in FAULTS for _ in range(SIZES["diag_per_fault"])], SEED["diag"]):
        stats, _ = per_run(run)
        first = stats["fused_kf"][1]
        hit = first >= 0
        k = kf(run)
        r = momentum_observer(k, dyn) - learned_kf.predict(residual_features(k))
        X = diagnosis_features(run, r / scale["learned_kf"], dyn, first)
        diag_X.append(X[hit])
        diag_y.append(run.fault[hit])
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(np.concatenate(diag_X), np.concatenate(diag_y))
    print(f"diagnosis model at {time.time() - t0:.0f} s")

    # -------------------------------------------------------------- test arms
    labels = ["none"] * SIZES["test_normal"] + [f for f in FAULTS for _ in range(SIZES["test_per_fault"])]
    order = np.random.default_rng(1).permutation(len(labels))          # mix faults across chunks
    labels = [labels[i] for i in order]
    T = {d: {"max": [], "first": []} for d in PHYS + BASELINES + list(FUSIONS)}
    fault, onset, preds = [], [], []
    for run in chunks(labels, SEED["test"]):
        stats, _ = per_run(run)
        for d, (m, f) in stats.items():
            T[d]["max"].append(m)
            T[d]["first"].append(f)
        fault.append(run.fault)
        onset.append(run.onset)
        first = stats["fused_kf"][1]
        k = kf(run)
        r = momentum_observer(k, dyn) - learned_kf.predict(residual_features(k))
        X = diagnosis_features(run, r / scale["learned_kf"], dyn, first)
        p = np.full(len(run.fault), "", dtype=object)
        hit = (first >= 0) & (run.fault != "none")
        if hit.any():
            p[hit] = clf.predict(X[hit])
        preds.append(p)
        print(f"  test arms {sum(len(x) for x in fault)}/{len(labels)} at {time.time() - t0:.0f} s")
    fault, onset, preds = np.concatenate(fault), np.concatenate(onset), np.concatenate(preds)
    T = {d: {k: np.concatenate(v) for k, v in x.items()} for d, x in T.items()}

    # -------------------------------------------------------------- metrics with bootstrap CIs
    normal = fault == "none"
    brng = np.random.default_rng(0)
    boot = {f: [brng.integers(0, k, k) for _ in range(BOOT)] for f, k in
            [("none", normal.sum())] + [(f, (fault == f).sum()) for f in FAULTS]}

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    results = {"robot": ROBOT.name,
               "plant": f"MuJoCo {LABEL} (Menagerie), per-unit damping/friction/armature/mass/payload variation",
               "sizes": SIZES, "kalman_sigma_a": sigma_a.tolist(), "false_alarm_target": FA, "bootstrap": BOOT,
               "budgets_per_run": list(BUDGETS), "run_seconds": T_RUN, "detectors": {}}
    np.savez_compressed(ROOT / "results" / f"{STEM}_runs.npz", fault=fault.astype(str), onset=onset,
                        **{f"{d}__max": T[d]["max"] for d in T}, **{f"{d}__first": T[d]["first"] for d in T})
    for d in T:
        run_max, first = T[d]["max"], T[d]["first"]
        hit = first >= 0
        neg = run_max[normal]
        thr_m = np.quantile(neg, 1 - FA)
        row = {"false_alarm_rate_test": float(hit[normal].mean()), "auc": float(roc_auc_score(~normal, run_max)),
               "per_fault": {}, "matched_1pct": {}, "matched_1pct_ci95": {}}
        for f in FAULTS:
            m = fault == f
            pos = run_max[m]
            delay = (first[m] * DT - onset[m])[hit[m] & (first[m] * DT >= onset[m])]
            row["per_fault"][f] = {"detection_rate": float(hit[m].mean()),
                                   "median_delay_ms": float(np.median(delay) * 1000) if len(delay) else None}
            row["matched_1pct"][f] = float((pos > thr_m).mean())
            row["matched_1pct_ci95"][f] = ci([(pos[bi] > np.quantile(neg[bn], 1 - FA)).mean()
                                              for bi, bn in zip(boot[f], boot["none"])])
        if STRICT:   # matched detection at stricter false-alarm budgets, thresholds from the fault-free test arms
            row["matched"] = {}
            for b in BUDGETS:
                thr_b = np.quantile(neg, 1 - b)
                row["matched"][str(b)] = {f: {"rate": float((run_max[fault == f] > thr_b).mean()),
                                              "ci95": ci([(run_max[fault == f][bi] > np.quantile(neg[bn], 1 - b)).mean()
                                                          for bi, bn in zip(boot[f], boot["none"])])}
                                          for f in FAULTS}
        allpos = run_max[~normal]
        aucs = []
        for b in range(300):
            bp = brng.integers(0, len(allpos), len(allpos))
            bn = boot["none"][b]
            aucs.append(roc_auc_score(np.r_[np.ones(len(bp)), np.zeros(len(bn))], np.r_[allpos[bp], neg[bn]]))
        row["auc_ci95"] = ci(aucs)
        results["detectors"][d] = row
    # paired bootstrap: is fused_kf really better than each alternative? (same resampled arms)
    paired = {}
    for d in ("observer", "naive", "learned_kf", "blackbox", "iforest", "fused") + tuple(n for n in BASELINES if n.startswith(("collisionnet", "lstm"))):
        diffs = []
        for b in range(300):
            bp = brng.integers(0, (~normal).sum(), (~normal).sum())
            bn = boot["none"][b]
            y = np.r_[np.ones(len(bp)), np.zeros(len(bn))]
            a1 = roc_auc_score(y, np.r_[T["fused_kf"]["max"][~normal][bp], T["fused_kf"]["max"][normal][bn]])
            a2 = roc_auc_score(y, np.r_[T[d]["max"][~normal][bp], T[d]["max"][normal][bn]])
            diffs.append(a1 - a2)
        paired[d] = {"auc_diff": float(np.mean(diffs)), "ci95": ci(diffs), "p_le_0": float(np.mean(np.array(diffs) <= 0))}
    results["fused_kf_minus_other_auc_paired"] = paired
    fm = (~normal) & (preds != "")
    results["diagnosis"] = {"accuracy": float((preds[fm] == fault[fm]).mean()), "labels": list(FAULTS),
                            "confusion_matrix": confusion_matrix(fault[fm], preds[fm].astype(str),
                                                                 labels=list(FAULTS)).tolist()}
    if ROBOT.name == "ur5e":
        own = json.loads((ROOT / "results" / "fault_detection.json").read_text())["detectors"]
        results["own_simulator_reference"] = {d: {"auc": own[d]["auc"], "matched_1pct": own[d]["matched_1pct"]}
                                              for d in ("naive", "observer", "learned", "fused", "fused_kf") if d in own}
    OUT.write_text(json.dumps(results, indent=2))
    print(f"total {time.time() - t0:.0f} s")
    for d, r in results["detectors"].items():
        print(f"{d:12s} FA {r['false_alarm_rate_test']:.3f} AUC {r['auc']:.3f} {np.round(r['auc_ci95'], 3)}  matched "
              + "  ".join(f"{f[:4]} {r['matched_1pct'][f]:.2f}" for f in FAULTS))
    print(json.dumps(paired, indent=1))
    print("diagnosis", results["diagnosis"]["accuracy"])
    return results


results = json.loads(OUT.read_text()) if "--plot-only" in sys.argv else run_benchmark()
FAULTS = results["diagnosis"]["labels"]

# ------------------------------------------------------------------ figure
BLUE, ORANGE, GRAY, AQUA, PURPLE, GOLD = "#2a78d6", "#eb6834", "#8a8984", "#1baf7a", "#8b5cf6", "#c99400"
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), facecolor=BG, gridspec_kw={"width_ratios": [1.55, 1]})
for a in ax:
    a.set_facecolor(BG)
SHOW = [("iforest", PURPLE, "Isolation Forest (no physics)"), ("blackbox", AQUA, "Black-box learned dynamics"),
        ("observer", ORANGE, "Momentum observer"), ("fused_kf", BLUE, "Fused + Kalman (physics + learning)")]
if "collisionnet_all" in results["detectors"]:
    SHOW.insert(2, ("collisionnet_all", GOLD, "CollisionNet-style CNN (supervised, all faults)"))
xx = np.arange(len(FAULTS))
w = 0.8 / len(SHOW)
for k, (d, col, lab) in enumerate(SHOW):
    v = np.array([results["detectors"][d]["matched_1pct"][f] for f in FAULTS])
    lo = np.array([results["detectors"][d]["matched_1pct_ci95"][f][0] for f in FAULTS])
    hi = np.array([results["detectors"][d]["matched_1pct_ci95"][f][1] for f in FAULTS])
    ax[0].bar(xx + (k - (len(SHOW) - 1) / 2) * w, v, width=w * 0.92, color=col, label=lab, edgecolor=BG, lw=1,
              yerr=[v - lo, hi - v], error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
ax[0].set_xticks(xx, FAULTS)
n_test = results.get("sizes", {}).get("test_normal", "?")
ax[0].set(title=f"MuJoCo {LABEL} fleet: detection at matched 1% false alarms", ylabel="faults detected (95% CI)",
          ylim=(0, 1.38))
ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax[0].legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
ax[0].grid(axis="y", color=GRID)

names = ["iforest", "blackbox", "naive", "observer", "learned", "fused", "fused_kf"]
labels = ["Isolation Forest", "black-box\ndynamics", "ID residual", "observer", "learned\nobserver", "fused",
          "fused +\nKalman"]
for d, lab in (("collisionnet_all", "CollisionNet\n(all faults)"), ("collisionnet", "CollisionNet\n(collisions)")):
    if d in results["detectors"]:
        names.insert(2, d)
        labels.insert(2, lab)
if "lstm_kf" in results["detectors"]:
    names.insert(names.index("learned") + 1, "lstm_kf")
    labels.insert(names.index("lstm_kf"), "LSTM observer\n(Lim et al.)")
yy = np.arange(len(names))
own_auc = [results.get("own_simulator_reference", {}).get(d, {}).get("auc", np.nan) for d in names]
mj = [results["detectors"][d] for d in names]
_shown = [r for r in mj if r["auc"] >= 0.85]
XMIN = min(0.885, min(r["auc_ci95"][0] for r in _shown) - 0.01)
XMAX = max(0.985, max(r["auc_ci95"][1] for r in _shown) + 0.007, np.nanmax(own_auc + [0]) + 0.007)
on = np.array([r["auc"] >= XMIN for r in mj])
ax[1].hlines(yy[on], [r["auc_ci95"][0] for r, o in zip(mj, on) if o], [r["auc_ci95"][1] for r, o in zip(mj, on) if o],
             color=BLUE, lw=2, alpha=0.5)
ax[1].plot([r["auc"] for r, o in zip(mj, on) if o], yy[on], "o", color=BLUE, ms=7, label=f"MuJoCo {LABEL} (95% CI)")
for y_, r, o in zip(yy, mj, on):
    if not o:   # far below the axis: show the value at the edge instead of squashing the scale
        ax[1].annotate(f"◀ {r['auc']:.2f} (off scale)", (XMIN + 0.001, y_), va="center", fontsize=8, color=BLUE)
if not np.all(np.isnan(own_auc)):
    ax[1].plot(own_auc, yy, "D", color=GRAY, ms=6, mfc=BG, mew=1.8, label="own simulator")
ax[1].set_yticks(yy, labels, fontsize=9)
ax[1].set_ylim(len(names) - 0.5, -1.6)
ax[1].set(title="Separation of faulty and normal arms", xlabel="AUC", xlim=(XMIN, XMAX))
ax[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
ax[1].grid(axis="x", color=GRID)
fig.tight_layout()
fig.savefig(ROOT / "results" / f"{STEM}.png", dpi=140)
