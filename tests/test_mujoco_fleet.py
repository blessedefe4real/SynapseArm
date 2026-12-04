import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from ml.fault_detection import DT, momentum_observer  # noqa: E402
from ml.mujoco_fleet import TAU_MAX, MujocoDynamics, URUnits, load_model, simulate_ur_fleet  # noqa: E402

dyn = MujocoDynamics()


def test_vendored_model_is_torque_driven_with_radian_limits():
    m = load_model()
    assert m.nu == 0 and m.nv == 6
    assert np.allclose(m.jnt_range[0], [-2 * np.pi, 2 * np.pi], atol=1e-3)   # radians, not degrees
    assert m.body("payload").id > 0 and np.isclose(m.opt.timestep, DT)


def test_energy_conserved_in_free_fall():
    m = load_model()
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    d = mujoco.MjData(m)
    d.qpos[:] = [0, -1.2, 1.4, -1.5, -1.57, 0]
    mujoco.mj_forward(m, d)
    e0 = d.energy.sum()
    for _ in range(250):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    assert d.energy[1] > 10 and abs(d.energy.sum() - e0) < 1e-3


def test_adapter_matches_arm_dynamics_interface():
    rng = np.random.default_rng(0)
    q, qd, qdd = rng.normal(size=(3, 4, 6))
    M = dyn.mass_matrix(q)
    assert np.allclose(M, M.swapaxes(1, 2)) and np.linalg.eigvalsh(M).min() > 0
    tau = dyn.rnea(q, qd, qdd)
    assert np.allclose(tau, np.einsum("nij,nj->ni", M, qdd) + dyn.bias(q, qd), atol=1e-9)
    assert np.allclose(dyn.rnea(q, 0 * qd, 0 * qdd), dyn.gravity(q))
    assert np.allclose(dyn.rnea(q, 0 * qd, 0 * qdd, gravity=False), 0, atol=1e-12)


@pytest.fixture(scope="module")
def fleet():
    return simulate_ur_fleet(4, ["none", "collision", "payload", "wear"], seed=3)


def test_fleet_tracks_within_torque_limits(fleet):
    assert np.abs(fleet.q - fleet.q_des).max() < 0.1
    assert np.all(np.abs(fleet.tau).max((0, 1)) <= TAU_MAX + 1.0)      # + sensor noise


def test_faulty_arms_match_their_twins_until_onset(fleet):
    twin = simulate_ur_fleet(4, ["none"] * 4, seed=3, units=fleet.units)
    R, Rt = momentum_observer(fleet, dyn), momentum_observer(twin, dyn)
    for n in (1, 2, 3):
        i = int(fleet.onset[n] / DT)
        assert np.abs(R[:i - 1, n] - Rt[:i - 1, n]).max() < 1e-6
        assert np.abs(R[i:, n] - Rt[i:, n]).max() > 0.5


def test_units_slice_and_concat():
    u = URUnits.sample(5, np.random.default_rng(1))
    both = URUnits.concat([u[:2], u[2:]])
    assert np.allclose(both.damping, u.damping) and both.mass_scale.shape == (5, 7)


# ----------------------------------------------------------------------------- second geometry: Franka Panda
from ml.fault_detection import kalman_velocity, naive_residual  # noqa: E402
from ml.mujoco_fleet import PANDA, ur_moves  # noqa: E402


def test_panda_model_is_seven_dof_torque_driven():
    m = load_model(PANDA)
    assert m.nu == 0 and m.nv == 7 and m.body("payload").id > 0
    assert np.allclose(m.jnt_range[3], [-3.0718, -0.0698])            # published joint-4 limits, radians
    assert np.isclose(m.body_mass[m.body("payload").id], 0.5)


def test_panda_moves_stay_inside_joint_limits():
    m = load_model(PANDA)
    q, _, _ = ur_moves(50, np.random.default_rng(0), robot=PANDA)
    assert q.shape[-1] == 7
    assert (q >= m.jnt_range[:, 0]).all() and (q <= m.jnt_range[:, 1]).all()


def test_panda_fleet_and_detectors_run_on_seven_joints():
    run = simulate_ur_fleet(3, ["none", "collision", "payload"], seed=7, t_run=4.0, robot=PANDA)
    assert run.q.shape == (2000, 3, 7) and (np.abs(run.tau) <= PANDA.tau_max + 1.0).all()
    pdyn = MujocoDynamics(robot=PANDA)
    r = momentum_observer(kalman_velocity(run, 0.3), pdyn)
    assert r.shape == run.q.shape and naive_residual(run, pdyn).shape == run.q.shape
    on = (run.onset[1:] / DT).astype(int)
    for n, i0 in zip((1, 2), on):          # each fault lifts the residual well above its own pre-fault level
        assert np.abs(r[i0:, n]).max() > 3 * np.abs(r[100:i0, n]).max()
