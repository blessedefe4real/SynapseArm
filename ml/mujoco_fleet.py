"""Independent validation: fleets of industrial arms simulated by MuJoCo (UR5e, Franka Panda).

The fault-detection results in `ml/fault_detection.py` come from a plant built on the project's own
Newton-Euler code, the same model the detectors use. This module removes that circularity:

* the plant is MuJoCo (its own integrator, constraint-based dry friction, armature), running the
  UR5e model from MuJoCo Menagerie with the manufacturer's published inertial parameters
  (third_party/ur5e, BSD licence), or the 7-DOF Franka Emika Panda model from the same collection
  (third_party/panda, Apache-2.0) as a second, quite different geometry;
* every simulated unit differs from that published model in ways the controller and detectors
  never see: joint damping and dry friction (+/-30%), armature (+/-20%), every link mass and
  inertia (+/-3%, standing in for manufacturing and model error), and payload (+/-0.3 kg);
* controller and detectors only use the nominal published model, through MuJoCo's inverse
  dynamics (`MujocoDynamics`), which exposes the same interface as `ArmDynamics` so the observer,
  Kalman filter, learned residual model and scoring code run unchanged.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ml.fault_detection import DT, FAULTS, KD, KP, FleetRun

ROOT = Path(__file__).resolve().parents[1]
T_RUN = 6.0


@dataclass(frozen=True)
class RobotSpec:
    """What the fleet simulator needs to know about one arm model."""
    name: str
    model_path: Path
    links: tuple            # bodies whose mass/inertia vary per unit (the payload body is appended)
    tau_max: np.ndarray     # joint torque limits (N m)
    damping: np.ndarray     # typical unit viscous friction (N m s/rad), unknown to the detectors
    frictionloss: np.ndarray  # typical unit dry friction (N m), unknown to the detectors
    armature: np.ndarray    # typical reflected rotor inertia (kg m^2), unknown to the detectors
    q_lo: np.ndarray        # joint-space box the point-to-point moves stay in (rad)
    q_hi: np.ndarray
    max_step: float = 1.2   # largest joint change per move (rad)

    @property
    def dof(self) -> int:
        return len(self.tau_max)


UR5E = RobotSpec(
    "ur5e", ROOT / "third_party" / "ur5e" / "ur5e_dynamics.xml",
    ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"),
    tau_max=np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0]),
    damping=np.array([3.0, 3.0, 2.0, 0.5, 0.5, 0.5]),
    frictionloss=np.array([4.0, 4.0, 3.0, 1.0, 1.0, 1.0]),
    armature=np.full(6, 0.1),
    q_lo=np.array([-2.6, -2.2, -2.4, -2.6, -2.6, -3.0]),
    q_hi=np.array([2.6, -0.9, -0.6, -0.6, 2.6, 3.0]))

# Franka Panda: torque limits from the datasheet (87 N m joints 1-4, 12 N m joints 5-7). Its joint
# friction is much lower than the UR5e's; the values follow the order of magnitude identified for the
# Panda in the literature (dry friction well under 1 N m), and vary +/-30% per unit like the UR5e's.
PANDA = RobotSpec(
    "panda", ROOT / "third_party" / "panda" / "panda_dynamics.xml",
    ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"),
    tau_max=np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]),
    damping=np.array([0.3, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1]),
    frictionloss=np.array([0.6, 0.6, 0.5, 0.5, 0.3, 0.3, 0.3]),
    armature=np.array([0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]),
    q_lo=np.array([-2.4, -1.4, -2.4, -2.8, -2.4, 0.4, -2.4]),
    q_hi=np.array([2.4, 1.4, 2.4, -0.4, 2.4, 3.4, 2.4]))

ROBOTS = {r.name: r for r in (UR5E, PANDA)}

# Backward-compatible UR5e names
MODEL_PATH, TAU_MAX, DAMPING, FRICTIONLOSS = UR5E.model_path, UR5E.tau_max, UR5E.damping, UR5E.frictionloss


def load_model(robot: RobotSpec = UR5E) -> mujoco.MjModel:
    m = mujoco.MjModel.from_xml_path(str(robot.model_path))
    assert abs(m.opt.timestep - DT) < 1e-12
    assert m.nv == robot.dof, (m.nv, robot.dof)
    return m


# ----------------------------------------------------------------------------- nominal model adapter
class MujocoDynamics:
    """The published nominal model, through MuJoCo inverse dynamics, with ArmDynamics' interface
    (mass_matrix, bias, rnea, gravity), batched over a leading axis by looping."""

    def __init__(self, model: mujoco.MjModel | None = None, robot: RobotSpec = UR5E):
        self.m = model or load_model(robot)
        self.d = mujoco.MjData(self.m)
        self.n = self.m.nv
        self._M = np.zeros((self.n, self.n))
        self.payload_body = self.m.body("payload").id

    def _loop(self, q, fn):
        q = np.atleast_2d(q)
        return np.stack([fn(i) for i in range(len(q))])

    def mass_matrix(self, q):
        q = np.atleast_2d(q)

        def one(i):
            self.d.qpos[:] = q[i]
            mujoco.mj_fwdPosition(self.m, self.d)
            mujoco.mj_fullM(self.m, self.d, self._M)          # MuJoCo >= 4 signature
            return self._M.copy()
        return self._loop(q, one)

    def bias(self, q, qd, friction=False):
        q, qd = np.atleast_2d(q), np.atleast_2d(qd)

        def one(i):
            self.d.qpos[:], self.d.qvel[:] = q[i], qd[i]
            mujoco.mj_fwdPosition(self.m, self.d)
            mujoco.mj_fwdVelocity(self.m, self.d)
            return self.d.qfrc_bias.copy()
        return self._loop(q, one)

    def rnea(self, q, qd, qdd, gravity=True, friction=False):
        q, qd, qdd = (np.atleast_2d(x) for x in (q, qd, qdd))
        g0 = self.m.opt.gravity.copy()
        if not gravity:
            self.m.opt.gravity[:] = 0

        def one(i):
            self.d.qpos[:], self.d.qvel[:], self.d.qacc[:] = q[i], qd[i], qdd[i]
            mujoco.mj_inverse(self.m, self.d)
            return self.d.qfrc_inverse.copy()
        try:
            return self._loop(q, one)
        finally:
            self.m.opt.gravity[:] = g0

    def gravity(self, q):
        q = np.atleast_2d(q)
        return self.bias(q, np.zeros_like(q))


# ----------------------------------------------------------------------------- the fleet
@dataclass
class URUnits:
    """Per-unit physical variation of a fleet (any robot; the name is historical)."""
    damping: np.ndarray        # (N, dof)
    frictionloss: np.ndarray   # (N, dof)
    armature: np.ndarray       # (N, dof)
    mass_scale: np.ndarray     # (N, links + 1) links + payload body
    payload_dm: np.ndarray     # (N,)

    @classmethod
    def sample(cls, n, rng, robot: RobotSpec = UR5E):
        d = robot.dof
        return cls(robot.damping * rng.uniform(0.7, 1.3, (n, d)), robot.frictionloss * rng.uniform(0.7, 1.3, (n, d)),
                   robot.armature * rng.uniform(0.8, 1.2, (n, d)), rng.uniform(0.97, 1.03, (n, len(robot.links) + 1)),
                   rng.uniform(-0.3, 0.3, n))

    def __getitem__(self, sl):
        return URUnits(*(getattr(self, f)[sl] for f in ("damping", "frictionloss", "armature", "mass_scale",
                                                        "payload_dm")))

    @classmethod
    def concat(cls, parts):
        return cls(*(np.concatenate([getattr(u, f) for u in parts])
                     for f in ("damping", "frictionloss", "armature", "mass_scale", "payload_dm")))


def ur_moves(n_runs, rng, t_run=T_RUN, robot: RobotSpec = UR5E):
    """Quintic rest-to-rest point-to-point moves in a comfortable part of the robot's joint space."""
    steps = int(t_run / DT)
    t = np.arange(steps) * DT
    lo, hi, d = robot.q_lo, robot.q_hi, robot.dof
    W = lo + rng.random((n_runs, 3, d)) * (hi - lo)
    for k in (1, 2):
        W[:, k] = np.clip(W[:, k - 1] + np.clip(W[:, k] - W[:, k - 1], -robot.max_step, robot.max_step), lo, hi)
    seg = t_run / 2
    q, qd, qdd = (np.empty((steps, n_runs, d)) for _ in range(3))
    for k in range(2):
        msk = (t >= k * seg) & (t < (k + 1) * seg) if k == 0 else t >= k * seg
        s = np.clip((t[msk] - k * seg) / seg, 0, 1)[:, None, None]
        D = (W[:, k + 1] - W[:, k])[None]
        q[msk] = W[:, k][None] + (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5) * D
        qd[msk] = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / seg * D
        qdd[msk] = (60 * s - 180 * s ** 2 + 120 * s ** 3) / seg ** 2 * D
    return q, qd, qdd


def _unit_model(base: mujoco.MjModel, u: URUnits, n: int, robot: RobotSpec = UR5E) -> mujoco.MjModel:
    m = copy.deepcopy(base)
    m.dof_damping[:] = u.damping[n]
    m.dof_frictionloss[:] = u.frictionloss[n]
    m.dof_armature[:] = u.armature[n]
    bodies = [m.body(nm).id for nm in robot.links + ("payload",)]
    for k, b in enumerate(bodies):
        m.body_mass[b] *= u.mass_scale[n, k]
        m.body_inertia[b] *= u.mass_scale[n, k]
    m.body_mass[m.body("payload").id] += u.payload_dm[n]
    return m


def simulate_ur_fleet(n_runs, faults=None, seed=0, units: URUnits | None = None, t_run=T_RUN,
                      robot: RobotSpec = UR5E):
    """MuJoCo fleet run under computed-torque control on the nominal published model.

    Faults (random onset 1.5-4.5 s): collision (30-100 N half-sine on the tool, 50-300 ms),
    payload (+0.8-2.5 kg picked up), wear (one joint's damping x3 and dry friction x2),
    actuator (one joint delivers 60-80% of commanded torque). Returns a FleetRun."""
    rng = np.random.default_rng(seed)
    base = load_model(robot)
    nominal = MujocoDynamics(base)
    dof = robot.dof
    faults = np.array(faults if faults is not None else ["none"] * n_runs)
    N = n_runs
    units = units if units is not None else URUnits.sample(N, np.random.default_rng(seed + 10_000), robot)
    q_d, qd_d, qdd_d = ur_moves(N, rng, t_run, robot)
    steps = q_d.shape[0]
    onset = np.where(faults == "none", np.nan, rng.uniform(1.5, 4.5, N))
    joint = np.where(np.isin(faults, ["wear", "actuator"]), rng.integers(0, dof, N), -1)
    f_dir = rng.normal(size=(N, 3))
    f_dir /= np.linalg.norm(f_dir, axis=1, keepdims=True)
    f_mag, f_dur = rng.uniform(30, 100, N), rng.uniform(0.05, 0.3, N)
    extra_mass, act_gain = rng.uniform(0.8, 2.5, N), rng.uniform(0.6, 0.8, N)

    models = [_unit_model(base, units, n, robot) for n in range(N)]
    datas = [mujoco.MjData(m) for m in models]
    for n, d in enumerate(datas):
        d.qpos[:] = q_d[0, n]
        mujoco.mj_forward(models[n], d)
    pid = base.body("payload").id
    Q, QD, TAU, QDT = (np.empty((steps, N, dof)) for _ in range(4))
    tau = np.empty((N, dof))
    applied = np.zeros(N, bool)
    for i in range(steps):
        t = i * DT
        q = np.array([d.qpos for d in datas])
        qd = np.array([d.qvel for d in datas])
        qm = q + rng.normal(0, 1e-5, (N, dof))
        qdm = qd + rng.normal(0, 2e-3, (N, dof))
        a_cmd = qdd_d[i] + KD * (qd_d[i] - qdm) + KP * (q_d[i] - qm)
        tau[:] = nominal.rnea(qm, qdm, a_cmd)
        tau_cmd = np.clip(tau, -robot.tau_max, robot.tau_max)
        Q[i], QD[i], QDT[i] = qm, qdm, qd
        TAU[i] = tau_cmd + rng.normal(0, 0.2, (N, dof))
        active = ~np.isnan(onset) & (t >= onset)
        for n in range(N):
            m, d = models[n], datas[n]
            tm = tau_cmd[n].copy()
            if active[n]:
                f = faults[n]
                if f == "actuator":
                    tm[joint[n]] *= act_gain[n]
                elif f == "wear" and not applied[n]:
                    m.dof_damping[joint[n]] *= 3.0
                    m.dof_frictionloss[joint[n]] *= 2.0
                    applied[n] = True
                elif f == "payload" and not applied[n]:
                    m.body_mass[pid] += extra_mass[n]
                    applied[n] = True
                elif f == "collision":
                    ph = (t - onset[n]) / f_dur[n]
                    d.xfrc_applied[pid, :3] = f_mag[n] * np.sin(np.pi * ph) * f_dir[n] if ph < 1 else 0.0
            d.qfrc_applied[:] = tm
            mujoco.mj_step(m, d)
    return FleetRun(Q, QD, TAU, qdd_d, q_d, faults, onset, joint, units, QDT)


__all__ = ["MujocoDynamics", "URUnits", "simulate_ur_fleet", "ur_moves", "load_model", "TAU_MAX", "FAULTS",
           "RobotSpec", "UR5E", "PANDA", "ROBOTS"]
