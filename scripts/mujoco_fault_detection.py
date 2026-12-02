"""Independent validation of the fault-detection study on MuJoCo-simulated UR5e arms.

    python scripts/mujoco_fault_detection.py              # ~6 min on CPU
    python scripts/mujoco_fault_detection.py --plot-only  # redraw the figure from the saved JSON

Same detectors and protocol as scripts/fault_detection.py (scales on one held-out set of arms,
thresholds on another, 1% false-alarm target, fusion tuned on calibration arms), but the plant is
MuJoCo running the published UR5e model, and every arm differs from it in ways the detectors don't
know. Adds bootstrap 95% confidence intervals over test runs.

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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from ml.fault_detection import (DT, FAULTS, LearnedResidual, debounce, detect, diagnosis_features,  # noqa: E402
                                kalman_velocity, momentum_observer, naive_residual, residual_features,
                                score_series)
from ml.mujoco_fleet import MujocoDynamics, simulate_ur_fleet  # noqa: E402

FA = 0.01
BOOT = 1000
OUT = ROOT / "results" / "mujoco_fault_detection.json"


def run_benchmark():
    dyn = MujocoDynamics()
    t0 = time.time()

    # ------------------------------------------------------------------ Kalman filter tuned for this arm
    tune = simulate_ur_fleet(16, seed=900)
    grid = [0.03, 0.1, 0.3, 1.0, 3.0]
    rmse = np.array([np.sqrt(((kalman_velocity(tune, s).qd - tune.qd_true)[100:] ** 2).mean((0, 1))) for s in grid])
    SIGMA_A = np.array(grid)[rmse.argmin(0)]
    raw_rmse = np.sqrt(((tune.qd - tune.qd_true)[100:] ** 2).mean((0, 1)))
    print(f"Kalman sigma_a per joint {SIGMA_A}, velocity RMSE {raw_rmse.round(5)} -> {rmse.min(0).round(5)}")

    # ------------------------------------------------------------------ fleet
    sets = {
        "train_normal": simulate_ur_fleet(100, seed=1000),
        "val_normal": simulate_ur_fleet(80, seed=2000),
        "cal_normal": simulate_ur_fleet(160, seed=5000),
        "diag_train": simulate_ur_fleet(160, [f for f in FAULTS for _ in range(40)], seed=3000),
        "test": simulate_ur_fleet(480, ["none"] * 160 + [f for f in FAULTS for _ in range(80)], seed=4000),
    }
    print(f"simulated {sum(len(s.fault) for s in sets.values())} MuJoCo runs in {time.time() - t0:.0f} s")


    def family(tag, transform=None):
        get = (lambda n: transform(sets[n])) if transform else (lambda n: sets[n])
        tr = get("train_normal")
        model = LearnedResidual().fit(residual_features(tr), momentum_observer(tr, dyn))
        out = {}
        for name in ("val_normal", "cal_normal", "diag_train", "test"):
            s = get(name)
            r = {"naive" + tag: naive_residual(s, dyn), "observer" + tag: momentum_observer(s, dyn)}
            r["learned" + tag] = r["observer" + tag] - model.predict(residual_features(s))
            out[name] = {k: v.astype(np.float32) for k, v in r.items()}
        return out


    t1 = time.time()
    res = family("")
    kf = family("_kf", lambda s: kalman_velocity(s, SIGMA_A))
    for n in res:
        res[n].update(kf[n])
    print(f"residuals in {time.time() - t1:.0f} s")

    BASE = ["naive", "observer", "learned", "naive_kf", "observer_kf", "learned_kf"]
    scale = {d: np.percentile(np.abs(res["val_normal"][d][100:]).reshape(-1, 6), 99, axis=0) for d in BASE}
    score = {d: {n: debounce(score_series(res[n][d], scale[d])) for n in res} for d in BASE}
    thr = {d: float(np.quantile(score[d]["cal_normal"].max(0), 1 - FA)) for d in BASE}


    def add_fusion(name, pair):
        def fs(n, fa):
            return np.maximum(*(score[d][n] / np.quantile(score[d]["cal_normal"].max(0), 1 - fa) for d in pair))
        fa_each = max(f for f in np.linspace(0.0, FA, 51) if (fs("cal_normal", f).max(0) > 1).mean() <= FA + 1e-9)
        score[name] = {n: fs(n, fa_each) for n in res}
        thr[name] = 1.0


    add_fusion("fused", ("learned", "naive"))
    add_fusion("fused_kf", ("learned_kf", "naive_kf"))
    DET = BASE + ["fused", "fused_kf"]

    # ------------------------------------------------------------------ evaluation with bootstrap CIs
    test = sets["test"]
    normal = test.fault == "none"
    rng = np.random.default_rng(0)
    boot_idx = {f: [rng.integers(0, k, k) for _ in range(BOOT)] for f, k in
                [("none", normal.sum())] + [(f, (test.fault == f).sum()) for f in FAULTS]}


    def ci(vals):
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


    results = {"plant": "MuJoCo UR5e (Menagerie), per-unit damping/friction/armature/mass/payload variation",
               "kalman_sigma_a": SIGMA_A.tolist(), "false_alarm_target": FA, "bootstrap": BOOT, "detectors": {}}
    for d in DET:
        run_max = score[d]["test"].max(0)
        hit, first = detect(score[d]["test"], thr[d])
        neg = run_max[normal]
        thr_m = np.quantile(neg, 1 - FA)
        row = {"false_alarm_rate_test": float(hit[normal].mean()), "auc": float(roc_auc_score(~normal, run_max)),
               "per_fault": {}, "matched_1pct": {}, "matched_1pct_ci95": {}}
        for f in FAULTS:
            m = test.fault == f
            pos = run_max[m]
            delay = (first[m] * DT - test.onset[m])[hit[m] & (first[m] * DT >= test.onset[m])]
            row["per_fault"][f] = {"detection_rate": float(hit[m].mean()),
                                   "median_delay_ms": float(np.median(delay) * 1000) if len(delay) else None}
            row["matched_1pct"][f] = float((pos > thr_m).mean())
            bs = [(pos[bi] > np.quantile(neg[bn], 1 - FA)).mean() for bi, bn in zip(boot_idx[f], boot_idx["none"])]
            row["matched_1pct_ci95"][f] = ci(bs)
        allpos = run_max[~normal]
        aucs = []
        for b in range(200):
            bp = rng.integers(0, len(allpos), len(allpos))
            bn = boot_idx["none"][b]
            y = np.r_[np.ones(len(bp)), np.zeros(len(bn))]
            aucs.append(roc_auc_score(y, np.r_[allpos[bp], neg[bn]]))
        row["auc_ci95"] = ci(aucs)
        results["detectors"][d] = row

    # diagnosis: alarms from fused_kf, signature from the learned observer residual
    hit_tr, first_tr = detect(score["fused_kf"]["diag_train"], 1.0)
    hit_te, first_te = detect(score["fused_kf"]["test"], 1.0)
    dtr = sets["diag_train"]
    Xtr = diagnosis_features(dtr, res["diag_train"]["learned_kf"] / scale["learned_kf"], dyn, first_tr)
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr[hit_tr], dtr.fault[hit_tr])
    fm = (~normal) & hit_te
    Xte = diagnosis_features(test, res["test"]["learned_kf"] / scale["learned_kf"], dyn, first_te)
    pred = clf.predict(Xte[fm])
    results["diagnosis"] = {"accuracy": float((pred == test.fault[fm]).mean()), "labels": list(FAULTS),
                            "confusion_matrix": confusion_matrix(test.fault[fm], pred, labels=list(FAULTS)).tolist()}
    own = json.loads((ROOT / "results" / "fault_detection.json").read_text())["detectors"]
    results["own_simulator_reference"] = {d: {"auc": own[d]["auc"], "matched_1pct": own[d]["matched_1pct"]}
                                          for d in ("naive", "observer", "learned", "fused", "fused_kf") if d in own}
    (ROOT / "results" / "mujoco_fault_detection.json").write_text(json.dumps(results, indent=2))
    print(f"total {time.time() - t0:.0f} s")
    for d in DET:
        r = results["detectors"][d]
        print(f"{d:12s} FA {r['false_alarm_rate_test']:.3f} AUC {r['auc']:.3f} {np.round(r['auc_ci95'], 3)}  matched "
              + "  ".join(f"{f[:4]} {r['matched_1pct'][f]:.2f}[{r['matched_1pct_ci95'][f][0]:.2f},{r['matched_1pct_ci95'][f][1]:.2f}]"
                          for f in FAULTS))
    print("diagnosis", results["diagnosis"]["accuracy"])

    return results


results = json.loads(OUT.read_text()) if "--plot-only" in sys.argv else run_benchmark()
FAULTS = results["diagnosis"]["labels"]

# ------------------------------------------------------------------ figure
BLUE, ORANGE, GRAY, INK, INK2, GRID, BG = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [1.5, 1]})
for a in ax:
    a.set_facecolor(BG)
SHOW = [("observer", ORANGE, "Momentum observer (rigid-body model)"), ("fused", GRAY, "Fused (fleet model)"),
        ("fused_kf", BLUE, "Fused + Kalman velocity")]
xx = np.arange(len(FAULTS))
for k, (d, col, lab) in enumerate(SHOW):
    v = np.array([results["detectors"][d]["matched_1pct"][f] for f in FAULTS])
    lo = np.array([results["detectors"][d]["matched_1pct_ci95"][f][0] for f in FAULTS])
    hi = np.array([results["detectors"][d]["matched_1pct_ci95"][f][1] for f in FAULTS])
    ax[0].bar(xx + (k - 1) * 0.27, v, width=0.25, color=col, label=lab, edgecolor=BG, lw=1.5,
              yerr=[v - lo, hi - v], error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
ax[0].set_xticks(xx, FAULTS)
ax[0].set(title="MuJoCo UR5e fleet: detection at matched 1% false alarms", ylabel="faults detected (95% CI)",
          ylim=(0, 1.35))
ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax[0].legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
ax[0].grid(axis="y", color=GRID)

names = ["naive", "observer", "learned", "fused", "fused_kf"]
labels = ["ID residual", "observer", "learned\nobserver", "fused", "fused +\nKalman"]
yy = np.arange(len(names))
own_auc = [results["own_simulator_reference"].get(d, {}).get("auc", np.nan) for d in names]
mj_auc = [results["detectors"][d]["auc"] for d in names]
mj_lo = [results["detectors"][d]["auc_ci95"][0] for d in names]
mj_hi = [results["detectors"][d]["auc_ci95"][1] for d in names]
ax[1].hlines(yy, mj_lo, mj_hi, color=BLUE, lw=2, alpha=0.5)
ax[1].plot(mj_auc, yy, "o", color=BLUE, ms=8, label="MuJoCo UR5e (95% CI)")
ax[1].plot(own_auc, yy, "D", color=GRAY, ms=7, mfc=BG, mew=1.8, label="own simulator (ABB-class arm)")
ax[1].set_yticks(yy, labels)
ax[1].set_ylim(len(names) - 0.5, -1.4)          # inverted, with headroom above the first row for the legend
ax[1].set(title="Own simulator vs independent MuJoCo plant", xlabel="AUC (fault vs normal runs)")
ax[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
ax[1].grid(axis="x", color=GRID)
fig.tight_layout()
fig.savefig(ROOT / "results" / "mujoco_fault_detection.png", dpi=140)
