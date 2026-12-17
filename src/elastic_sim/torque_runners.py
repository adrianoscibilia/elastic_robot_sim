"""Torque-driven rollouts for dynamic-model identification datasets.

The position-tracking runners record the *controller command* they synthesize,
which is not a joint torque consistent with the dynamics and is computed
differently by each backend.  For identification the label has to be exact, so
these runners invert the arrangement: a torque is computed from the model and
injected as a pure generalized force, and the simulator only ever answers the
question "what motion does this torque produce?".

The applied torque is then exact by construction and *identical* across
backends, so any MuJoCo/Newton disagreement shows up purely as state
divergence rather than as an unexplained torque difference.

Passive effects are deliberately neutralized in both backends and re-injected
through the applied torque.  MuJoCo maps a URDF ``<dynamics damping=...>`` to
a passive viscous force while Newton maps the same attribute to a PD
controller gain, so leaving the importers to their own conventions would make
the two backends simulate different machines.  After neutralization both
integrate ``M(q) qdd + C(q,qd) qd + g(q) = tau_solver`` and nothing else.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping

import numpy as np

from .assets import AssetSpec
from .identification import COULOMB_EPSILON, FrictionModel
from .materialized import MaterializedTrajectory
from .plant_extras import plant_rollout

if TYPE_CHECKING:  # pragma: no cover - import kept out of the runtime path
    from .plant_extras import PlantExtras

TorqueLaw = Callable[[float, np.ndarray, np.ndarray], "TorqueCommand"]


@dataclass(frozen=True)
class InitialState:
    """Opt-in start state of a MuJoCo rollout (sim2real S2R_01 T-3.1).

    Passed as ``initial_state=`` to :func:`run_mujoco_torque` and
    :func:`run_mujoco_elastic_torque`; ``None`` there (the default) is the
    historical start, bit for bit: the motor at the trajectory's ``(q, dq)``
    at ``t = 0``, no deflection, the link moving with the motor. A ``None``
    field here keeps that field's historical value.

    * ``q_motor``, ``dq_motor``: the motor (rigid runner: the joint) state.
    * ``deflection`` (elastic runner only): ``delta = theta_motor - q_link``
      per joint, so a linear spring transmits ``tau_s = K delta``; either an
      array or a callable ``(mujoco, model, data, indices) -> delta``
      evaluated on the built model with the motor state already written
      (``indices``: ``motor_qpos``, ``motor_dof``, ``elastic_qpos``,
      ``elastic_dof`` integer arrays), e.g. a static equilibrium.
    * ``dq_link`` (elastic runner only): the link velocity; default the
      motor's.
    """

    q_motor: np.ndarray | None = None
    dq_motor: np.ndarray | None = None
    deflection: Any = None
    dq_link: np.ndarray | None = None


@dataclass(frozen=True)
class TorqueCommand:
    """One controller evaluation, split so its parts stay auditable."""

    total: np.ndarray
    feedforward: np.ndarray
    feedback: np.ndarray


class RolloutDiverged(RuntimeError):
    """A rollout went numerically unstable; the bag carries no physics.

    A ``RuntimeError`` so callers that already caught the historical
    non-finite error keep working.  ``kind`` is ``non_finite`` or the MuJoCo
    warning name (``mjWARN_BADQACC``/``BADQPOS``/``BADQVEL``); ``dof`` is the
    simulator's own DOF index when the backend reports one, and ``joint`` the
    asset joint it belongs to.
    """

    def __init__(self, message: str, *, kind: str, time: float, dof: int | None = None,
                 joint: str | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.time = float(time)
        self.dof = dof
        self.joint = joint

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "time": self.time, "mujoco_dof": self.dof, "joint": self.joint,
                "message": str(self)}


#: MuJoCo resets ``qacc`` (``BADQACC``) or the whole state and keeps
#: integrating, so a diverged rollout never goes non-finite and the finite
#: check alone never fires (`R5_09` F-1: 17 h in ``validate_path`` on a reset
#: iiwa ``pd`` bag).  These counters are the only reliable trace.
_MUJOCO_INSTABILITY_WARNINGS = ("mjWARN_BADQACC", "mjWARN_BADQPOS", "mjWARN_BADQVEL")


def _mujoco_instability_indices(mujoco: Any) -> np.ndarray:
    return np.asarray([int(getattr(mujoco.mjtWarning, name)) for name in _MUJOCO_INSTABILITY_WARNINGS])


def _raise_on_mujoco_instability(mujoco: Any, model: Any, data: Any, indices: np.ndarray,
                                 sample_time: float, dof_to_joint: Mapping[int, str]) -> None:
    """Raise :class:`RolloutDiverged` if MuJoCo flagged an instability."""
    numbers = data.warning.number[indices]
    if not numbers.any():
        return
    which = int(np.flatnonzero(numbers)[0])
    name = _MUJOCO_INSTABILITY_WARNINGS[which]
    dof = int(data.warning.lastinfo[indices[which]])
    joint = dof_to_joint.get(dof)
    if joint is None and 0 <= dof < model.nv:
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.dof_jntid[dof]))
    raise RolloutDiverged(
        f"MuJoCo {name} at t={sample_time:.6f}s on DOF {dof} ({joint}); the simulator reset its "
        "state, so the rest of this rollout would be unphysical",
        kind=name, time=sample_time, dof=dof, joint=joint,
    )


def joint_inertia_floor(pin: Any, model: Any, data: Any, configurations: np.ndarray) -> np.ndarray:
    """Smallest diagonal joint-space inertia seen along a path.

    Distal wrist joints of a 7-DoF arm carry inertias three to four orders of
    magnitude below the shoulder (``izz = 3e-4`` on the iiwa's last link), so
    a single scalar PD gain that is gentle at the base is violently unstable
    at the wrist.  Gains are therefore scaled by this per-joint inertia.
    """
    return np.min(_inertia_diagonals(pin, model, data, configurations), axis=0)


def _inertia_diagonals(pin: Any, model: Any, data: Any, configurations: np.ndarray) -> np.ndarray:
    configurations = np.atleast_2d(np.asarray(configurations, dtype=float))
    return np.asarray([np.diag(np.asarray(pin.crba(model, data, q), dtype=float)).copy() for q in configurations])


def _sample_inertia_diagonals(
    asset: AssetSpec, n_samples: int, seed: int, bounds: tuple[tuple[float, float], ...] | None,
) -> np.ndarray:
    """``(n_samples, n_joints)`` link-side inertia diagonals sampled inside ``bounds``.

    ``bounds`` defaults to each joint's own URDF limit (``[-pi, pi]`` when
    absent); pass an explicit per-joint ``(lo, hi)`` sequence (e.g. from
    ``excitation.effective_position_window``) to sample the same joint range
    the excitation trajectories actually live in instead of the full URDF
    range (R4_03 Sec 1) -- harmless for a periodic joint, but the two ranges
    can differ a lot on a robot with very wide URDF limits.
    """
    from . import identification as idn

    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    pin, model, data = idn.build_model(asset)
    joints = asset.resolve_active_joints()
    if bounds is None:
        lower = np.asarray([-np.pi if joint.lower is None else joint.lower for joint in joints], dtype=float)
        upper = np.asarray([np.pi if joint.upper is None else joint.upper for joint in joints], dtype=float)
    else:
        bounds_array = np.asarray(bounds, dtype=float).reshape(-1, 2)
        if len(bounds_array) != len(joints):
            raise ValueError(f"bounds has {len(bounds_array)} entries, expected {len(joints)} (one per active joint)")
        lower, upper = bounds_array[:, 0], bounds_array[:, 1]
    rng = np.random.default_rng(seed)
    return _inertia_diagonals(pin, model, data, lower + (upper - lower) * rng.random((n_samples, len(joints))))


def link_inertia_envelope(
    asset: AssetSpec, *, n_samples: int = 512, seed: int = 0,
    bounds: tuple[tuple[float, float], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Median and minimum link-side inertia ``M_ii`` of each joint over its range.

    This is a property of the robot, not of any one trajectory, so it is
    sampled uniformly inside the joint limits (or ``bounds``, when given).
    The median sizes transmission damping; the minimum bounds the highest
    transmission mode, which on the iiwa is the wrist (``M_77 = 3e-4 kg
    m^2``), not the rotor.
    """
    diagonals = _sample_inertia_diagonals(asset, n_samples, seed, bounds)
    return np.median(diagonals, axis=0), np.min(diagonals, axis=0)


def link_inertia_max(
    asset: AssetSpec, *, n_samples: int = 512, seed: int = 0,
    bounds: tuple[tuple[float, float], ...] | None = None,
) -> np.ndarray:
    """Maximum link-side inertia ``M_ii`` of each joint over its range (or ``bounds``).

    The worst-case (softest-effective) corner for the control/transmission
    separation bound ``k >= (5 omega)^2 J_eff`` uses this, not the median
    ``link_inertia_envelope`` sizes damping with (R4_02 Sec 7, R4_03 Sec 2).
    """
    diagonals = _sample_inertia_diagonals(asset, n_samples, seed, bounds)
    return np.max(diagonals, axis=0)


class ComputedTorqueController:
    """Computed-torque (inverse-dynamics) tracking controller.

    ``compensates_friction``: its command embeds ``+friction(dq)``, which is
    why the runners hold the friction subtraction with the command.

    ``tau = rnea(q, dq, ddq_ref + kd*e_dot + kp*e) + friction(dq)``

    Substituting this into ``M qdd + C qd + g = tau - friction`` cancels the
    model exactly and leaves ``e_ddot + kd e_dot + kp e = 0``, so a single
    scalar gain pair fixes the closed-loop bandwidth of every joint.  That
    matters here: the iiwa's joint-space inertia matrix has a condition
    number around 1.5e4, so independent per-joint PD gains cannot decouple the
    axes and either drift or go unstable.

    The property that makes this usable as an identification label is that the
    commanded torque still satisfies ``tau = rnea(q, dq, qdd) + friction(dq)``
    on the *achieved* state, because the closed loop drives the achieved
    acceleration to the commanded one.  The label therefore stays exactly
    consistent with the dynamics while the trajectory stays bounded.
    """

    def __init__(
        self,
        asset: AssetSpec,
        trajectory: MaterializedTrajectory,
        *,
        friction: FrictionModel | None = None,
        natural_frequency: float = 25.0,
        damping_ratio: float = 1.0,
        effort_limit: np.ndarray | None = None,
        epsilon: float | None = None,
        inertia_scale: float = 1.0,
    ) -> None:
        from . import identification as idn

        if natural_frequency <= 0.0 or damping_ratio <= 0.0:
            raise ValueError("natural_frequency and damping_ratio must be positive")
        if inertia_scale <= 0.0:
            raise ValueError("inertia_scale must be positive")
        self.asset = asset
        self.trajectory = trajectory
        self.friction = FrictionModel.from_asset(asset) if friction is None else friction
        self.epsilon = self.friction.epsilon if epsilon is None else float(epsilon)
        self.natural_frequency = float(natural_frequency)
        self.damping_ratio = float(damping_ratio)
        self.inertia_scale = float(inertia_scale)
        # Error-dynamics gains, in 1/s^2 and 1/s -- not torque gains.
        self.kp = self.natural_frequency**2
        self.kd = 2.0 * self.damping_ratio * self.natural_frequency
        self._pin, self._model, self._data = idn.build_model(asset)
        # A nominal controller's model can be systematically wrong about the
        # arm's mass (R5_00 Sec 5.4 item 2); 1.0, the default, is a no-op.
        self._model, self._data = idn.scale_model_inertias(self._pin, self._model, self.inertia_scale)
        self._idn = idn
        if effort_limit is None:
            effort_limit = np.asarray([
                joint.effort if joint.effort is not None else np.inf
                for joint in asset.resolve_active_joints()
            ], dtype=float)
        self.effort_limit = np.asarray(effort_limit, dtype=float)

    compensates_friction = True

    def stability_margin(self, time_step: float) -> float:
        """Return ``kd * dt``; explicit integration of the error needs it < 2."""
        return float(self.kd * float(time_step))

    def __call__(self, t: float, q: np.ndarray, dq: np.ndarray) -> TorqueCommand:
        q_ref, dq_ref, ddq_ref = self.trajectory(float(t))
        q = np.asarray(q, dtype=float)
        dq = np.asarray(dq, dtype=float)
        feedforward = self._idn.inverse_dynamics(
            self._pin, self._model, self._data, q_ref, dq_ref, ddq_ref,
            friction=self.friction, epsilon=self.epsilon,
        )
        commanded = ddq_ref + self.kd * (dq_ref - dq) + self.kp * (q_ref - q)
        total = self._idn.inverse_dynamics(
            self._pin, self._model, self._data, q, dq, commanded,
            friction=self.friction, epsilon=self.epsilon,
        )
        total = np.clip(total, -self.effort_limit, self.effort_limit)
        return TorqueCommand(total=total, feedforward=feedforward, feedback=total - feedforward)


# Retained name for callers that want the plain feedforward-plus-PD form.
FeedforwardPDController = ComputedTorqueController


class _ViewerPacer:
    """Render at wall-clock speed from a rollout stepping far faster.

    Identification rollouts integrate at 0.5 ms or less; drawing every step
    would both crawl and swamp the viewer.  This renders only often enough to
    hit ``fps`` and sleeps to keep playback near ``realtime_scale``.
    """

    def __init__(self, viewer: Any, time_step: float, realtime_scale: float, fps: float = 60.0) -> None:
        self.viewer = viewer
        self.stride = max(1, int(round(1.0 / (fps * max(time_step, 1e-9) / max(realtime_scale, 1e-9)))))
        self.frame_period = self.stride * time_step / max(realtime_scale, 1e-9)
        self._next = None

    def running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def should_render(self, index: int) -> bool:
        return self.viewer is not None and index % self.stride == 0

    def pace(self) -> None:
        now = _time.perf_counter()
        if self._next is None:
            self._next = now
        self._next += self.frame_period
        remaining = self._next - _time.perf_counter()
        if remaining > 0.0:
            _time.sleep(remaining)
        else:
            self._next = _time.perf_counter()


class _NewtonStep:
    """Replay ``solver.step`` as a CUDA graph on GPU devices.

    A single-world rollout launches dozens of small kernels per step, so
    Python-side launch overhead dominates: uncaptured, one step costs ~3 ms,
    about 8x the captured cost, with bit-identical results.  The loop swaps
    two state objects, so one graph is kept per ``(state_in, state_out)``
    pair.  A capture records kernels without running them, hence the launch
    right after it.  The time step is baked into the graph; any other ``dt``
    and any step with contacts enabled run uncaptured.
    """

    def __init__(self, model: Any, solver: Any, *, enabled: bool = True) -> None:
        import warp as wp

        self._wp, self.solver = wp, solver
        self.enabled = enabled and wp.get_device(model.device).is_cuda
        self.device = model.device
        self._graphs: dict[tuple[int, int], Any] = {}
        self._dt: float | None = None

    def __call__(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float) -> None:
        if not self.enabled or (self._dt is not None and not np.isclose(dt, self._dt, rtol=1e-9, atol=0.0)):
            self.solver.step(state_in, state_out, control, contacts, dt)
            return
        key = (id(state_in), id(state_out))
        graph = self._graphs.get(key)
        if graph is None:
            self._dt = dt
            with self._wp.ScopedCapture(device=self.device) as capture:
                self.solver.step(state_in, state_out, control, contacts, dt)
            graph = self._graphs[key] = capture.graph
        self._wp.capture_launch(graph)


def _open_viewer(kind: str, asset: AssetSpec, trajectory: MaterializedTrajectory, *args: Any) -> Any:
    from . import visualization

    cls = visualization.MujocoVisualizer if kind == "mujoco" else visualization.NewtonVisualizer
    return cls(asset, trajectory).open(*args)


def _close_viewer(viewer: Any) -> None:
    if viewer is not None:
        try:
            viewer.close()
        except Exception:  # pragma: no cover - viewer teardown is best effort
            pass


def _result(
    time: np.ndarray,
    trajectory: MaterializedTrajectory,
    joint_names: tuple[str, ...],
    q: list, dq: list, tau: list, tau_ff: list, tau_fb: list,
    *, q_motor: list | None = None, dq_motor: list | None = None,
    tau_link: list | None = None, ddq: np.ndarray | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    time = np.asarray(time, dtype=float)
    q_array = np.asarray(q, dtype=float)
    dq_array = np.asarray(dq, dtype=float)
    if ddq is None:
        ddq = np.gradient(dq_array, time, axis=0) if len(time) > 2 else np.zeros_like(dq_array)
    planned = trajectory.sample()
    motor_q = q_array if q_motor is None else np.asarray(q_motor, dtype=float)
    motor_dq = dq_array if dq_motor is None else np.asarray(dq_motor, dtype=float)
    tau_array = np.asarray(tau, dtype=float)
    result = {
        "time": time,
        "q_ref": _resample(planned["q"], trajectory.time, time),
        "dq_ref": _resample(planned["dq"], trajectory.time, time),
        "q_link": q_array, "dq_link": dq_array, "ddq_link": np.asarray(ddq, dtype=float),
        "q_motor": motor_q, "dq_motor": motor_dq,
        "tau_motor": tau_array,
        # A rigid chain has no transmission compliance, so the link-side
        # generalized force is the applied joint torque itself.
        "tau_link": tau_array if tau_link is None else np.asarray(tau_link, dtype=float),
        "tau_feedforward": np.asarray(tau_ff, dtype=float),
        "tau_feedback": np.asarray(tau_fb, dtype=float),
        "joint_names": joint_names,
    }
    result.update(extra or {})
    return result


def _resample(values: np.ndarray, source_time: np.ndarray, target_time: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == len(target_time) and np.allclose(source_time[: len(target_time)], target_time):
        return values
    return np.column_stack([np.interp(target_time, source_time, values[:, i]) for i in range(values.shape[1])])


# ---------------------------------------------------------------------------
# MuJoCo
# ---------------------------------------------------------------------------

class _ImplicitLinkFriction:
    """Link friction integrated velocity-implicitly in MuJoCo's Euler step.

    Output-side friction is applied by the runners as a generalized force, so
    MuJoCo integrates it explicitly, and an explicit tanh friction law is
    stable only while ``(b + c / epsilon) h / M_eff`` stays below about one
    (`R6_00` Sec 3).  On the arms' distal links it does not: the iiwa's A7
    link carries ``M_77 = 3e-4 kg m^2`` against 1 Nm of Coulomb friction at
    ``epsilon = 1e-3``, a ratio near 200 at the elastic step.  The Coulomb
    term is bounded, so the rollout does not blow up -- the velocity chatters
    by ``h c / M`` around every zero crossing instead, which is not physics.

    This applies the same law linearized at the current velocity and
    integrated implicitly: with ``S`` the friction's velocity Jacobian (one
    rank-one ``s_j [1 1; 1 1]`` block per elastic joint, since the link
    coordinate is ``theta + e``, or ``s_j`` on a rigid joint), the step
    solves ``(M + h D + h S) a = F`` -- ``D`` being the damping MuJoCo's Euler
    already treats implicitly -- and adds ``g = -h S a`` to the applied force,
    so MuJoCo's own ``(M + h D) a' = F + g`` reproduces ``a``.  The friction
    that acted over the step is then ``f(v) + S (v' - v)``: the law evaluated
    at the end-of-step velocity to first order, which is what an implicit
    integrator does.  Magnitudes and law are unchanged.
    """

    def __init__(self, mujoco: Any, model: Any, link_dofs: list[tuple[int, ...]]) -> None:
        if int(model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_EULER):
            raise ValueError("the implicit link-friction step is derived for MuJoCo's Euler integrator")
        self.mujoco, self.model = mujoco, model
        nv = int(model.nv)
        self.h = float(model.opt.timestep)
        euler_damping = not (int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP))
        damping = np.asarray(model.dof_damping, dtype=float).copy() if euler_damping else np.zeros(nv)
        self._base = np.diag(self.h * damping)
        self._incidence = np.zeros((nv, len(link_dofs)))
        for joint, dofs in enumerate(link_dofs):
            self._incidence[list(dofs), joint] = 1.0
        self._mass = np.zeros((nv, nv))

    def correction(self, data: Any, slope: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(g, a)``: the force to add and the acceleration the step will integrate."""
        self.mujoco.mj_fullM(self.model, self._mass, data.qM)
        force = self._mass @ data.qacc
        stiff = (self._incidence * np.asarray(slope, dtype=float)[None, :]) @ self._incidence.T
        accel = np.linalg.solve(self._mass + self._base + self.h * stiff, force)
        return -self.h * stiff @ accel, accel


def _sample(instrument: Any, q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the controller reads: the in-loop instrument's output, or the true state."""
    if instrument is None:
        return q, dq
    return instrument.sample(q, dq)


@plant_rollout
def run_mujoco_torque(
    asset: AssetSpec,
    trajectory: MaterializedTrajectory,
    controller: TorqueLaw,
    *,
    time_step: float = 0.002,
    friction: FrictionModel | None = None,
    config: Mapping[str, Any] | None = None,
    disable_contacts: bool = True,
    visualize: bool = False,
    realtime_scale: float = 1.0,
    control_decimation: int = 1,
    armature: np.ndarray | None = None,
    extras: "PlantExtras | None" = None,
    instrument: Any = None,
    implicit_friction: bool = False,
    initial_state: InitialState | None = None,
    model_setup: Callable[[Any, Any], None] | None = None,
) -> dict[str, Any]:
    """Integrate ``asset`` under an injected joint torque in MuJoCo.

    ``initial_state`` (:class:`InitialState`, its motor fields only) and
    ``model_setup`` (``(mujoco, model) -> None``, called once after the build,
    before the data is made: e.g. in-memory inertials) are sim2real's opt-in
    hooks (S2R_01 T-3.1, T-2.2); ``None`` keeps today's rollout bit for bit.

    ``control_decimation`` evaluates the controller every ``N`` physics steps
    and holds the applied torque between updates (zero-order hold, as a real
    drive does).  The recorded label is still the applied torque, not the
    command, so this changes *what physical drive* is being simulated, not
    the identification-correctness property that makes the label exact.

    Round 6 (`R6_00` Sec 2.3) makes this tier the ``K -> infinity`` limit of
    the elastic robots instead of a bare rigid chain: ``armature`` puts the
    nominal rotor inertia on each joint, ``extras`` its link friction and
    motor ripple (the spring effects have nothing to act on), and
    ``instrument`` closes the loop on measured, delayed signals
    (:class:`elastic_sim.measurement.LoopInstrument`).  The result then also
    carries the per-step ``tau_applied``, ``friction_motor`` and
    ``friction_link`` a caller needs to form the link-side torque
    ``tau_s = rnea(q, dq, ddq) + f_link``.  Every one of them defaults to the
    historical behaviour.
    """
    import mujoco

    from .plant_extras import NO_EXTRAS

    if control_decimation < 1:
        raise ValueError("control_decimation must be >= 1")

    from .generic_mujoco_runner import _build_model, _joint_addresses

    if tuple(trajectory.joint_names) != tuple(asset.joint_names):
        raise ValueError("Trajectory joint_names must match asset active_joints exactly")
    extras = NO_EXTRAS if extras is None else extras
    friction = FrictionModel.from_asset(asset) if friction is None else friction
    model, _ = _build_model(asset, mujoco, time_step, body_overrides=dict(config or {}).get("body_overrides", {}),
                            tendons=rotor_tendons(asset) if armature is not None else None)
    neutralize_mujoco_passive(model)
    if disable_contacts:
        disable_mujoco_contacts(model)
    active = _joint_addresses(model, mujoco, tuple(asset.joint_names))
    # Resolved once: two integer index arrays used for fancy indexing instead
    # of a Python-level dict/tuple lookup and list comprehension every step.
    qpos_idx = np.asarray([qpos for qpos, _ in active], dtype=int)
    dof_idx = np.asarray([dof for _, dof in active], dtype=int)
    if armature is not None:
        _set_rotor_armature(model, mujoco, asset, dof_idx, armature)
    if model_setup is not None:
        model_setup(mujoco, model)
    data = mujoco.MjData(model)
    if armature is not None or model_setup is not None:
        mujoco.mj_setConst(model, data)
    effort_limit = np.asarray(
        [joint.effort if joint.effort is not None else np.inf for joint in asset.resolve_active_joints()],
        dtype=float,
    )
    with_extras = not extras.is_empty
    implicit = (
        _ImplicitLinkFriction(mujoco, model, [(int(dof),) for dof in dof_idx])
        if implicit_friction and extras.link_friction is not None else None
    )
    # A model-free controller compensates nothing, so the plant's friction is
    # plain physics and acts on the live velocity every step; only a
    # controller that embeds friction compensation must have it held (below).
    live_friction = not getattr(controller, "compensates_friction", True)

    q0, dq0, _ = trajectory(0.0)
    if initial_state is not None:
        if initial_state.deflection is not None or initial_state.dq_link is not None:
            raise ValueError("a rigid rollout has no deflection: InitialState.deflection/dq_link must be None")
        q0 = q0 if initial_state.q_motor is None else np.asarray(initial_state.q_motor, dtype=float)
        dq0 = dq0 if initial_state.dq_motor is None else np.asarray(initial_state.dq_motor, dtype=float)
    data.qpos[qpos_idx] = q0
    data.qvel[dof_idx] = dq0
    mujoco.mj_forward(model, data)

    grid = np.arange(0.0, trajectory.duration + 0.5 * time_step, time_step)
    q_rows, dq_rows, ddq_rows, tau_rows, ff_rows, fb_rows = [], [], [], [], [], []
    applied_rows, motor_friction_rows, link_friction_rows = [], [], []
    viewer = _open_viewer("mujoco", asset, trajectory, model, data) if visualize else None
    pacer = _ViewerPacer(viewer, time_step, realtime_scale)
    started = _time.perf_counter()
    command = None
    unstable = _mujoco_instability_indices(mujoco)
    dof_to_joint = {int(dof): name for dof, name in zip(dof_idx, asset.joint_names)}
    for index, sample_time in enumerate(grid):
        if not pacer.running():
            break
        # Checked for the step that just ended, so report the time it started at
        # (MuJoCo's own warning prints the same).
        _raise_on_mujoco_instability(mujoco, model, data, unstable,
                                     float(grid[index - 1]) if index else 0.0, dof_to_joint)
        q = data.qpos[qpos_idx].copy()
        dq = data.qvel[dof_idx].copy()
        if not (np.isfinite(q).all() and np.isfinite(dq).all()):
            raise RolloutDiverged(f"MuJoCo torque rollout became non-finite at t={sample_time:.6f}s",
                                  kind="non_finite", time=float(sample_time))
        if index % control_decimation == 0:
            # ``command.total`` of a computed-torque controller already embeds
            # friction compensation at *this* (q, dq): ``ComputedTorqueController``
            # computes it as ``rnea(q, dq, commanded_ddq, friction=...)``, so
            # subtracting ``friction.torque(dq)`` here with the *same* dq exactly
            # cancels that embedded term, leaving a smooth rnea-only torque
            # applied to the physics.  Recomputing this subtraction with a
            # *fresher* dq on later, un-decimated steps looked more exact on
            # paper, but it uncancels that embedded term into a live
            # disturbance with the friction model's full slope
            # (viscous + coulomb/epsilon, ~100 Nm/(rad/s) here) while the
            # command that would counter it stays frozen for the rest of the
            # window -- confirmed empirically to blow the rollout up
            # (qacc -> 1e11) at control_decimation as low as 2 on this
            # asset's low-inertia wrist joint.  Holding the whole solver
            # torque constant for the window (recomputed only here) is the
            # numerically stable choice; it costs a small, bounded residual
            # between the recorded label and rnea(achieved state) that grows
            # with decimation (~1.5e-8 Nm through decimation 4, ~0.016 Nm at
            # decimation 8 on a 2 rad/s^2 trajectory) instead of an unbounded
            # one.
            #
            # That argument holds for the controllers that *embed* friction
            # (``compensates_friction``).  A model-free one (``pd``,
            # ``velocity_pi``) has no embedded term to uncancel: its command is
            # held, and the friction below is the plant's own, evaluated on
            # the live velocity every step.  Its stability is then a property
            # of the plant and the step, which `R6_00` Sec 3's load-time bound
            # ``(b + c / epsilon) h / M_eff <= 1`` checks (`dataset_bounds`).
            measured_q, measured_dq = _sample(instrument, q, dq)
            command = controller(float(sample_time), measured_q, measured_dq)
            if not live_friction:
                motor_friction = friction.torque(dq)
                solver_torque = command.total - motor_friction
        if live_friction:
            motor_friction = friction.torque(dq)
            solver_torque = command.total - motor_friction
        applied = solver_torque
        if with_extras:
            link_friction_torque = extras.link_friction_torque(dq)
            ripple = extras.ripple_torque(q, effort_limit)
            applied = solver_torque + link_friction_torque + ripple
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dof_idx] = applied
        mujoco.mj_forward(model, data)
        acceleration = data.qacc[dof_idx].copy()
        if with_extras:
            if implicit is not None:
                correction, full = implicit.correction(data, extras.link_friction_slope(dq))
                data.qfrc_applied[:] += correction
                acceleration = full[dof_idx]
                link_friction_torque = link_friction_torque + correction[dof_idx]
            applied_rows.append(command.total + ripple)
            motor_friction_rows.append(motor_friction)
            link_friction_rows.append(-link_friction_torque)
        q_rows.append(q)
        dq_rows.append(dq)
        ddq_rows.append(acceleration)
        tau_rows.append(command.total)
        ff_rows.append(command.feedforward)
        fb_rows.append(command.feedback)
        if pacer.should_render(index):
            viewer.render(float(sample_time), q)
            pacer.pace()
        if index + 1 == len(grid):
            break
        mujoco.mj_step(model, data)
    _close_viewer(viewer)

    extra: dict[str, Any] = {"backend": "mujoco", "mode": "rigid", "wall_time": _time.perf_counter() - started}
    if with_extras:
        extra.update(tau_applied=np.asarray(applied_rows), friction_motor=np.asarray(motor_friction_rows),
                     friction_link=np.asarray(link_friction_rows))
    if armature is not None:
        extra["armature"] = np.asarray(armature, dtype=float)
    if instrument is not None:
        extra.update(instrument.history())
    return _result(
        grid[: len(q_rows)], trajectory, tuple(asset.joint_names),
        q_rows, dq_rows, tau_rows, ff_rows, fb_rows,
        ddq=np.asarray(ddq_rows, dtype=float),
        extra=extra,
    )


def neutralize_mujoco_passive(model: Any) -> None:
    """Remove importer-supplied damping, friction loss and armature."""
    model.dof_damping[:] = 0.0
    model.dof_frictionloss[:] = 0.0
    model.dof_armature[:] = 0.0


def disable_mujoco_contacts(model: Any) -> None:
    """Turn off all contact generation for an identification rollout.

    Excitation trajectories are validated collision-free against the real
    geometry before they are ever simulated, so contacts can only add forces
    that are not part of the model being identified.

    Disabling them is also a correctness requirement for the elastic chain.
    Inserting a transmission body between two links means MuJoCo no longer
    sees them as a parent/child pair and stops excluding their contact
    automatically, so neighbouring links are detected deeply interpenetrated
    at their shared joint and the resulting forces silently lock the arm.
    """
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0


# ---------------------------------------------------------------------------
# Newton
# ---------------------------------------------------------------------------

@plant_rollout
def run_newton_torque(
    asset: AssetSpec,
    trajectory: MaterializedTrajectory,
    controller: TorqueLaw,
    *,
    time_step: float = 0.002,
    friction: FrictionModel | None = None,
    config: Mapping[str, Any] | None = None,
    disable_contacts: bool = True,
    visualize: bool = False,
    realtime_scale: float = 1.0,
    solver_order: tuple[str, ...] = ("SolverFeatherstone", "SolverMuJoCo", "SolverSemiImplicit"),
    capture_graph: bool = True,
    control_decimation: int = 1,
    armature: np.ndarray | None = None,
    extras: "PlantExtras | None" = None,
    instrument: Any = None,
    implicit_friction: bool = False,
) -> dict[str, Any]:
    """Integrate ``asset`` under an injected joint torque in Newton.

    ``armature``/``extras``/``instrument`` mirror ``run_mujoco_torque``.  The
    velocity-implicit link friction is MuJoCo-only (it rides on MuJoCo's own
    implicit-damping solve), so ``implicit_friction`` with link friction is
    refused here rather than silently integrated differently.

    ``SolverFeatherstone`` is preferred deliberately: it is an independent
    reduced-coordinate implementation, whereas ``SolverMuJoCo`` would run
    MuJoCo's own engine under Newton's API and could not serve as a
    cross-check.
    """
    from .generic_newton_runner import _as_numpy, _build_rigid_model, _new_solver
    from .plant_extras import NO_EXTRAS

    if armature is not None:
        _reject_newton_rotor_coupling(asset)
    if control_decimation < 1:
        raise ValueError("control_decimation must be >= 1")
    if tuple(trajectory.joint_names) != tuple(asset.joint_names):
        raise ValueError("Trajectory joint_names must match asset active_joints exactly")
    extras = NO_EXTRAS if extras is None else extras
    _refuse_newton_implicit(implicit_friction, extras)
    friction = FrictionModel.from_asset(asset) if friction is None else friction
    built, newton = _build_rigid_model(asset, gravity=tuple((config or {}).get("gravity", asset.gravity)))
    model = built.model
    neutralize_newton_passive(model)
    if armature is not None:
        _set_newton_armature(model, [built.qd_index[name] for name in asset.joint_names],
                             np.asarray(armature, dtype=float))
    effort_limit = np.asarray(
        [joint.effort if joint.effort is not None else np.inf for joint in asset.resolve_active_joints()],
        dtype=float,
    )
    live_friction = not getattr(controller, "compensates_friction", True)
    with_extras = not extras.is_empty
    state_in, state_out = model.state(), model.state()
    control = model.control()
    if not hasattr(control, "joint_f"):
        raise RuntimeError("This Newton build does not expose Control.joint_f for torque control")
    solver = _new_solver(model, newton, order=solver_order)
    step = _NewtonStep(model, solver, enabled=capture_graph and disable_contacts)
    contacts = model.contacts()
    direct = tuple(
        cls for cls in (getattr(newton.solvers, "SolverMuJoCo", None), getattr(newton.solvers, "SolverFeatherstone", None))
        if cls is not None
    )
    needs_ik = not isinstance(solver, direct) if direct else True

    names = tuple(asset.joint_names)
    # Resolved once: integer index arrays used for fancy indexing instead of
    # a per-step, per-joint dict lookup.
    q_idx = np.asarray([built.q_index[name] for name in names], dtype=int)
    qd_idx = np.asarray([built.qd_index[name] for name in names], dtype=int)
    q0, dq0, _ = trajectory(0.0)
    initial_q = _as_numpy(state_in.joint_q).reshape(-1)
    initial_dq = _as_numpy(state_in.joint_qd).reshape(-1)
    initial_q[q_idx] = q0
    initial_dq[qd_idx] = dq0
    state_in.joint_q.assign(initial_q.astype("float32"))
    state_in.joint_qd.assign(initial_dq.astype("float32"))
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    grid = np.arange(0.0, trajectory.duration + 0.5 * time_step, time_step)
    torque_buffer = np.zeros(model.joint_dof_count, dtype=np.float32)
    q_rows, dq_rows, tau_rows, ff_rows, fb_rows = [], [], [], [], []
    viewer = _open_viewer("newton", asset, trajectory, model) if visualize else None
    pacer = _ViewerPacer(viewer, time_step, realtime_scale)
    started = _time.perf_counter()
    command = None
    for index, sample_time in enumerate(grid):
        if not pacer.running():
            break
        state_q = _as_numpy(state_in.joint_q).reshape(-1)
        state_dq = _as_numpy(state_in.joint_qd).reshape(-1)
        q = state_q[q_idx].astype(float)
        dq = state_dq[qd_idx].astype(float)
        if not (np.isfinite(q).all() and np.isfinite(dq).all()):
            raise RolloutDiverged(f"Newton torque rollout became non-finite at t={sample_time:.6f}s",
                                  kind="non_finite", time=float(sample_time))
        if index % control_decimation == 0:
            # See run_mujoco_torque: hold the friction subtraction with the
            # same (stale) command, not the current dq, or the embedded
            # friction-cancellation term in ``command.total`` uncancels into
            # an undamped disturbance and diverges.
            measured_q, measured_dq = _sample(instrument, q, dq)
            command = controller(float(sample_time), measured_q, measured_dq)
            if not live_friction:
                solver_torque = command.total - friction.torque(dq)
        if live_friction:
            solver_torque = command.total - friction.torque(dq)
        if with_extras:
            solver_torque = (solver_torque + extras.link_friction_torque(dq)
                             + extras.ripple_torque(q, effort_limit))
        q_rows.append(q)
        dq_rows.append(dq)
        tau_rows.append(command.total)
        ff_rows.append(command.feedforward)
        fb_rows.append(command.feedback)
        if index + 1 == len(grid):
            break
        torque_buffer.fill(0.0)
        torque_buffer[qd_idx] = solver_torque
        control.joint_f.assign(torque_buffer)
        state_in.clear_forces()
        if not disable_contacts:
            model.collide(state_in, contacts)
        step(state_in, state_out, control, contacts, float(grid[index + 1] - sample_time))
        if needs_ik:
            newton.eval_ik(model, state_out, state_out.joint_q, state_out.joint_qd)
        if pacer.should_render(index):
            viewer.render(float(sample_time), state_out, q)
            pacer.pace()
        state_in, state_out = state_out, state_in
    _close_viewer(viewer)

    extra = {"backend": "newton", "mode": "rigid", "solver": type(solver).__name__,
             "independent_of_mujoco": type(solver).__name__ != "SolverMuJoCo",
             "wall_time": _time.perf_counter() - started}
    if instrument is not None:
        extra.update(instrument.history())
    return _result(
        grid[: len(q_rows)], trajectory, names, q_rows, dq_rows, tau_rows, ff_rows, fb_rows,
        extra=extra,
    )


def _refuse_newton_implicit(implicit_friction: bool, extras: "PlantExtras") -> None:
    if implicit_friction and extras.link_friction is not None:
        raise NotImplementedError(
            "the velocity-implicit link friction of a round-6 config is MuJoCo-only; audit it on "
            "Newton with the plant extras off (R6_00 Sec 3)"
        )


# ---------------------------------------------------------------------------
# Rotor coupling (AssetSpec.rotor_coupling)
# ---------------------------------------------------------------------------

def rotor_coupling_matrix(asset: AssetSpec) -> np.ndarray:
    """``C`` with rotor ``i`` turning at ``C[i] @ dq``: the identity unless the asset declares a coupling."""
    names = tuple(asset.joint_names)
    index = {name: i for i, name in enumerate(names)}
    matrix = np.eye(len(names))
    for rotor, row in asset.rotor_coupling().items():
        matrix[index[rotor]] = 0.0
        for joint, value in row.items():
            matrix[index[rotor], index[joint]] = value
    return matrix


def rotor_inertia_matrix(asset: AssetSpec, rotor_inertia: np.ndarray) -> np.ndarray:
    """Joint-space rotor inertia ``C^T diag(J) C`` (``diag(J)`` for an uncoupled asset)."""
    coupling = rotor_coupling_matrix(asset)
    rotor = np.asarray(rotor_inertia, dtype=float).reshape(-1)
    return coupling.T @ np.diag(rotor) @ coupling


def rotor_tendons(asset: AssetSpec, prefix: str = "") -> dict[str, dict[str, float]]:
    """MuJoCo fixed tendons carrying the coupled rotors: ``rotor__<joint>`` over the ``<prefix><joint>`` DOFs.

    A coupled rotor's inertia is the tendon's armature (``J J_t^T J_t`` in the mass matrix, ``J_t = C[i]``);
    MuJoCo's per-DOF armature can only put it on the diagonal.  ``prefix`` is ``motor__`` on an elastic chain,
    whose rotors sit on the motor DOFs.
    """
    return {f"rotor__{rotor}": {prefix + joint: value for joint, value in row.items()}
            for rotor, row in asset.rotor_coupling().items()}


def _set_rotor_armature(model: Any, mujoco: Any, asset: AssetSpec, dofs: np.ndarray, rotor: np.ndarray) -> None:
    """Put each rotor on its DOF's armature, or on its ``rotor__`` tendon when the asset couples it."""
    rotor = np.asarray(rotor, dtype=float).reshape(-1)
    coupled = asset.rotor_coupling()
    for index, name in enumerate(asset.joint_names):
        if name in coupled:
            tendon = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, f"rotor__{name}")
            if tendon < 0:
                raise ValueError(f"rotor of {name!r} is coupled but the model has no rotor__{name} tendon")
            model.dof_armature[int(dofs[index])] = 0.0
            model.tendon_armature[tendon] = rotor[index]
        else:
            model.dof_armature[int(dofs[index])] = rotor[index]


def _reject_newton_rotor_coupling(asset: AssetSpec) -> None:
    if asset.rotor_coupling():
        raise NotImplementedError(f"asset {asset.name!r} couples its rotors (rotor_coupling): MuJoCo only")


# ---------------------------------------------------------------------------
# Elastic transmissions
# ---------------------------------------------------------------------------

def effective_inertia(rotor_inertia: np.ndarray, link_inertia: np.ndarray) -> np.ndarray:
    """Reduced inertia of a rotor and a link coupled by a spring."""
    rotor = np.asarray(rotor_inertia, dtype=float)
    link = np.asarray(link_inertia, dtype=float)
    return rotor * link / (rotor + link)


def control_separation_ratio(
    stiffness: np.ndarray, rotor_inertia: np.ndarray, link_inertia_max: np.ndarray, natural_frequency: float,
) -> np.ndarray:
    """Per-joint ``sqrt(k / J_eff) / omega``: closed-loop bandwidth vs the open-loop transmission mode.

    Below ~5 the ``SeaMotorController``'s feedback linearization and the
    plant's own transmission dynamics are not cleanly separated in frequency
    (R4_02 Sec 7, R4_03 Sec 2).  Uses the *maximum* link inertia over the
    robot's range (the worst, softest-effective corner), not the median
    ``link_inertia_envelope`` value damping is derived from.
    """
    j_eff = effective_inertia(rotor_inertia, link_inertia_max)
    return np.sqrt(np.asarray(stiffness, dtype=float) / j_eff) / float(natural_frequency)


@dataclass(frozen=True)
class TransmissionSpec:
    """Series-elastic transmission parameters for every active joint.

    ``rotor_inertia`` is the motor-side inertia reflected through the gear
    ratio, which for an industrial arm joint is of order 0.1 kg m^2.  It is
    declared explicitly rather than inferred from the fictional transmission
    body's mass: the builders would otherwise derive a rotor inertia around
    1e-6 kg m^2, five orders of magnitude too small, and the motor side would
    be violently stiffer than anything the integrator can follow.

    It is applied as joint *armature*, not as body inertia.  A geared rotor
    adds inertia about its own joint axis only; writing it into the fictional
    body's inertia tensor would instead load every downstream joint with it
    and change the arm being identified.

    The body's *mass* is kept negligible so that inserting a transmission does
    not add weight the real robot does not carry.

    ``link_inertia_floor`` is the smallest link-side inertia each joint sees.
    The transmission mode is a two-mass oscillation of rotor against link, at
    ``sqrt(k / J_eff)`` with ``J_eff = J_rotor J_link / (J_rotor + J_link)``;
    when the link is far lighter than the rotor, as at the iiwa wrist, the
    mode is set by the link and is many times faster than the rotor alone
    suggests.  Without it the rotor-only estimate is used.
    """

    stiffness: np.ndarray
    damping: np.ndarray
    rotor_inertia: np.ndarray
    intermediate_mass: float = 1.0e-3
    link_inertia_floor: np.ndarray | None = None
    damping_ratio: np.ndarray | None = None

    def __post_init__(self) -> None:
        stiffness = np.asarray(self.stiffness, dtype=float).reshape(-1)
        damping = np.asarray(self.damping, dtype=float).reshape(-1)
        rotor = np.broadcast_to(np.asarray(self.rotor_inertia, dtype=float).reshape(-1), stiffness.shape).copy()
        if stiffness.shape != damping.shape:
            raise ValueError("stiffness and damping must have the same length")
        if np.any(stiffness <= 0.0) or np.any(damping < 0.0) or np.any(rotor <= 0.0):
            raise ValueError("stiffness and rotor_inertia must be positive, damping non-negative")
        if self.intermediate_mass <= 0.0:
            raise ValueError("intermediate_mass must be positive")
        object.__setattr__(self, "stiffness", stiffness)
        object.__setattr__(self, "damping", damping)
        object.__setattr__(self, "rotor_inertia", rotor)
        for name in ("link_inertia_floor", "damping_ratio"):
            value = getattr(self, name)
            if value is not None:
                value = np.broadcast_to(np.asarray(value, dtype=float).reshape(-1), stiffness.shape).copy()
                if name == "link_inertia_floor" and np.any(value <= 0.0):
                    raise ValueError("link_inertia_floor must be positive")
                object.__setattr__(self, name, value)

    @classmethod
    def from_damping_ratio(
        cls, stiffness: np.ndarray, damping_ratio: np.ndarray, rotor_inertia: np.ndarray,
        link_inertia: np.ndarray, link_inertia_floor: np.ndarray | None = None, **kwargs,
    ) -> "TransmissionSpec":
        """Derive damping from stiffness and inertia: ``d = 2 zeta sqrt(k J_eff)``.

        ``link_inertia`` is a nominal (typically median) value, so ``zeta`` is
        the damping ratio of the transmission mode in a typical configuration.
        """
        stiffness = np.asarray(stiffness, dtype=float).reshape(-1)
        shape = stiffness.shape
        zeta = np.broadcast_to(np.asarray(damping_ratio, dtype=float).reshape(-1), shape)
        rotor = np.broadcast_to(np.asarray(rotor_inertia, dtype=float).reshape(-1), shape)
        link = np.broadcast_to(np.asarray(link_inertia, dtype=float).reshape(-1), shape)
        if np.any(zeta < 0.0) or np.any(link <= 0.0):
            raise ValueError("damping_ratio must be non-negative and link_inertia positive")
        damping = 2.0 * zeta * np.sqrt(stiffness * effective_inertia(rotor, link))
        floor = link if link_inertia_floor is None else link_inertia_floor
        return cls(stiffness, damping, rotor, link_inertia_floor=floor, damping_ratio=zeta, **kwargs)

    @classmethod
    def uniform(
        cls, n_dof: int, stiffness: float, *, damping_ratio: float = 0.05,
        rotor_inertia: float = 0.1, **kwargs,
    ) -> "TransmissionSpec":
        """Build a uniform transmission from a stiffness and a damping ratio."""
        stiffness_array = np.full(n_dof, float(stiffness))
        rotor = np.full(n_dof, float(rotor_inertia))
        damping = 2.0 * float(damping_ratio) * np.sqrt(stiffness_array * rotor)
        return cls(stiffness_array, damping, rotor, **kwargs)

    def natural_frequency(self) -> np.ndarray:
        """Highest transmission resonance in Hz, used to bound the integration step."""
        inertia = self.rotor_inertia if self.link_inertia_floor is None else effective_inertia(
            self.rotor_inertia, self.link_inertia_floor
        )
        return np.sqrt(self.stiffness / inertia) / (2.0 * np.pi)

    def closed_loop_mode_frequency(
        self, link_inertia: np.ndarray, *, natural_frequency: float = 25.0, damping_ratio: float = 1.0,
        frequency_grid_hz: np.ndarray | None = None,
    ) -> np.ndarray:
        """Per-joint *observable* resonance in Hz under ``SeaMotorController``'s feedback.

        ``natural_frequency()`` is the right bound for the integration step
        (open-loop, worst-case), but it is the wrong prediction for what a
        rollout actually shows: ``SeaMotorController`` commands ``tau_m =
        rnea(q_m, dq_m, a_cmd) + J_r a_cmd``, ``a_cmd = ddq_ref + kd*(dq_ref -
        dq_m) + kp*(q_ref - q_m)``. ``rnea`` is affine in its acceleration
        argument (``rnea(q, dq, ddq) = M(q) ddq + h(q, dq)``), so the
        feedback contributes an *extra* motor-side stiffness/damping of
        ``(M_ii + J_r) kp`` / ``(M_ii + J_r) kd``, on top of the
        transmission's own ``(k, d)`` -- a motor-side damper roughly ten
        times the transmission's on a heavy joint at the shipped gains
        (R3_12 Sec 1).

        Returns the frequency where the deflection ``|theta_m - theta_l)|``
        per unit motor-side torque peaks (a swept frequency-response
        magnitude, matching what an FFT of a real rollout's deflection
        channel measures), **not** the least-damped pole's own frequency: an
        earlier version returned that instead and was off by up to ~30% on
        mid-weight joints and flatly wrong (0 Hz, "no resonance") on heavy
        ones, because a heavily damped system's pole frequency and its
        forced-response peak are different quantities in general -- checked
        against a direct simulation via ``R3_14 Sec 1.4``'s reference table.
        This is a diagnostic only; the mode/ζ tests use a windowed on/off
        *contrast*, not this function's output, as their acceptance
        criterion, since even this corrected version is a single-joint
        linearization (no cross-joint coupling, gravity or the true ``M(q)``
        trajectory) and not tight enough to assert per-joint by itself.
        """
        link_inertia = np.broadcast_to(np.asarray(link_inertia, dtype=float), self.stiffness.shape)
        kp = float(natural_frequency) ** 2
        kd = 2.0 * float(damping_ratio) * float(natural_frequency)
        if frequency_grid_hz is None:
            frequency_grid_hz = np.logspace(0.0, 3.0, 400)
        omega = 2.0 * np.pi * np.asarray(frequency_grid_hz, dtype=float)
        identity = np.eye(4)
        frequencies = np.empty_like(self.stiffness)
        for i in range(len(self.stiffness)):
            k, d, j_r, j_l = self.stiffness[i], self.damping[i], self.rotor_inertia[i], link_inertia[i]
            extra_k = (j_l + j_r) * kp
            extra_d = (j_l + j_r) * kd
            # State [theta_m, theta_l, thetadot_m, thetadot_l]; a disturbance
            # torque u applied at the motor node (b) probes the deflection
            # (c = theta_m - theta_l) the same way an excitation probe does.
            a = np.array([
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [-(k + extra_k) / j_r, k / j_r, -(d + extra_d) / j_r, d / j_r],
                [k / j_l, -k / j_l, d / j_l, -d / j_l],
            ])
            b = np.array([0.0, 0.0, 1.0 / j_r, 0.0])
            c = np.array([1.0, -1.0, 0.0, 0.0])
            magnitude = np.array([np.abs(c @ np.linalg.solve(1j * w * identity - a, b)) for w in omega])
            frequencies[i] = float(frequency_grid_hz[np.argmax(magnitude)])
        return frequencies

    def required_time_step(self, samples_per_period: float = 20.0) -> float:
        return float(1.0 / (samples_per_period * float(np.max(self.natural_frequency()))))

    def require_stable_step(self, time_step: float, *, samples_per_period: float = 20.0) -> None:
        """Fail loudly when ``time_step`` cannot resolve the transmission mode."""
        required = self.required_time_step(samples_per_period)
        if float(time_step) > required:
            peak = float(np.max(self.natural_frequency()))
            raise ValueError(
                f"time_step={time_step:g}s cannot resolve a {peak:.1f} Hz transmission mode; "
                f"use time_step <= {required:.2e}s or reduce stiffness"
            )

    def as_mapping(self, joint_names: tuple[str, ...], *, motor_stiffness: float = 0.0,
                   motor_damping: float = 0.0) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "stiffness": float(self.stiffness[index]),
                "damping": float(self.damping[index]),
                "motor_stiffness": float(motor_stiffness),
                "motor_damping": float(motor_damping),
                "intermediate_mass": float(self.intermediate_mass),
                "link_mass": None,
                # Kept negligible on purpose: the rotor inertia is applied as
                # joint armature so it loads only its own motor axis.
                "intermediate_inertia_x": None,
                "intermediate_inertia_y": None,
                "intermediate_inertia_z": None,
            }
            for index, name in enumerate(joint_names)
        }


class SeaMotorController:
    """Motor-side computed torque for a series-elastic joint.

    ``tau_m = rnea(q_m, dq_m, a_cmd) + J_rotor a_cmd + friction(dq_m)`` with
    ``a_cmd = ddq_ref + kd e_dot + kp e`` on the motor coordinate.

    The rigid ``rnea`` term is essential and easy to get wrong: the motor
    joint of a serial chain carries the inertia of every downstream body, not
    just its own rotor.  Sizing the controller by the rotor inertia alone
    under-estimates the true motor-side inertia by a factor of roughly fifty
    on this arm, which leaves the loop far too soft and drives the motor into
    a large-amplitude oscillation against its torque limit.

    Control is deliberately collocated (motor position feeds back on motor
    torque).  Closing the loop on the link instead is non-collocated and goes
    unstable as the transmission softens, which is exactly the regime the
    soft tiers of the dataset are meant to explore.
    """

    def __init__(
        self,
        asset: AssetSpec,
        trajectory: MaterializedTrajectory,
        transmission: TransmissionSpec,
        *,
        natural_frequency: float = 25.0,
        damping_ratio: float = 1.0,
        friction: FrictionModel | None = None,
        effort_limit: np.ndarray | None = None,
        epsilon: float | None = None,
        inertia_scale: float = 1.0,
    ) -> None:
        from . import identification as idn

        if natural_frequency <= 0.0 or damping_ratio <= 0.0:
            raise ValueError("natural_frequency and damping_ratio must be positive")
        if inertia_scale <= 0.0:
            raise ValueError("inertia_scale must be positive")
        self.asset = asset
        self.trajectory = trajectory
        self.transmission = transmission
        self.friction = FrictionModel.from_asset(asset) if friction is None else friction
        self.epsilon = self.friction.epsilon if epsilon is None else float(epsilon)
        self.natural_frequency = float(natural_frequency)
        self.damping_ratio = float(damping_ratio)
        self.inertia_scale = float(inertia_scale)
        self.kp = self.natural_frequency**2
        self.kd = 2.0 * self.damping_ratio * self.natural_frequency
        self._pin, self._model, self._data = idn.build_model(asset)
        # See ComputedTorqueController: a no-op at the default 1.0.
        self._model, self._data = idn.scale_model_inertias(self._pin, self._model, self.inertia_scale)
        self._idn = idn
        if effort_limit is None:
            effort_limit = np.asarray([
                joint.effort if joint.effort is not None else np.inf
                for joint in asset.resolve_active_joints()
            ], dtype=float)
        self.effort_limit = np.asarray(effort_limit, dtype=float)
        # The rotors through the asset's motor coupling (diag(J) when it has none).
        self._rotor = rotor_inertia_matrix(asset, transmission.rotor_inertia)

    compensates_friction = True

    def stability_margin(self, time_step: float) -> float:
        return float(self.kd * float(time_step))

    def __call__(
        self, t: float, q_motor: np.ndarray, dq_motor: np.ndarray, tau_spring: np.ndarray
    ) -> TorqueCommand:
        q_ref, dq_ref, ddq_ref = self.trajectory(float(t))
        q_motor = np.asarray(q_motor, dtype=float)
        dq_motor = np.asarray(dq_motor, dtype=float)
        # What the motor would have to supply with no tracking error at all.
        feedforward = self._idn.inverse_dynamics(
            self._pin, self._model, self._data, q_ref, dq_ref, ddq_ref,
            friction=self.friction, epsilon=self.epsilon,
        )
        commanded = ddq_ref + self.kd * (dq_ref - dq_motor) + self.kp * (q_ref - q_motor)
        total = self._idn.inverse_dynamics(
            self._pin, self._model, self._data, q_motor, dq_motor, commanded,
            friction=self.friction, epsilon=self.epsilon,
        ) + self._rotor @ commanded
        total = np.clip(total, -self.effort_limit, self.effort_limit)
        return TorqueCommand(total=total, feedforward=feedforward, feedback=total - feedforward)


@plant_rollout
def run_mujoco_elastic_torque(
    asset: AssetSpec,
    trajectory: MaterializedTrajectory,
    controller: TorqueLaw,
    transmission: TransmissionSpec,
    *,
    time_step: float = 0.0002,
    friction: FrictionModel | None = None,
    config: Mapping[str, Any] | None = None,
    check_step: bool = True,
    disable_contacts: bool = True,
    visualize: bool = False,
    realtime_scale: float = 1.0,
    control_decimation: int = 1,
    extras: "PlantExtras | None" = None,
    instrument: Any = None,
    implicit_friction: bool = False,
    initial_state: InitialState | None = None,
    model_setup: Callable[[Any, Any], None] | None = None,
) -> dict[str, Any]:
    """Torque-driven rollout of a series-elastic chain in MuJoCo.

    ``initial_state`` (:class:`InitialState`: motor state, deflection, link
    velocity) and ``model_setup`` (``(mujoco, model) -> None``, called once
    after the build and the transmission's stiffness/damping/armature, before
    the data is made) are sim2real's opt-in hooks (S2R_01 T-3.1, T-2.2);
    ``None`` keeps today's rollout bit for bit.

    The motor torque is injected on the motor joint; the transmission spring
    is MuJoCo's own zero-reference joint stiffness on the elastic joint.
    Feedback is taken from the *motor* side because motor-side control of a
    flexible joint is collocated and therefore stable for soft transmissions.

    ``control_decimation`` evaluates the controller every ``N`` physics steps
    and holds the applied torque between updates (zero-order hold); see
    ``run_mujoco_torque`` for why this does not affect label correctness.

    ``extras`` adds the non-Lagrangian plant effects of
    :mod:`elastic_sim.plant_extras` (link-side friction, a nonlinear spring,
    torque ripple, the transmission error).  ``None`` -- the default -- is
    round 4's plant exactly.  They are applied as generalized forces every
    physics step, never held with the control decimation: they are the plant,
    not a command.

    ``instrument`` and ``implicit_friction`` are round 6's controller loop and
    link-friction integration; see ``run_mujoco_torque``.
    """
    import mujoco

    from .plant_extras import NO_EXTRAS

    extras = NO_EXTRAS if extras is None else extras

    if control_decimation < 1:
        raise ValueError("control_decimation must be >= 1")

    from .generic_mujoco_runner import _build_model, _elastic_addresses

    if tuple(trajectory.joint_names) != tuple(asset.joint_names):
        raise ValueError("Trajectory joint_names must match asset active_joints exactly")
    if check_step:
        transmission.require_stable_step(time_step)
    names = tuple(asset.joint_names)
    friction = FrictionModel.from_asset(asset) if friction is None else friction
    effort_limit = np.asarray(
        [joint.effort if joint.effort is not None else np.inf for joint in asset.resolve_active_joints()],
        dtype=float,
    )
    parameters = transmission.as_mapping(names)
    model, _ = _build_model(asset, mujoco, time_step, elastic_transmissions=parameters,
                            body_overrides=dict(config or {}).get("body_overrides", {}),
                            tendons=rotor_tendons(asset, "motor__"))
    neutralize_mujoco_passive(model)
    if disable_contacts:
        disable_mujoco_contacts(model)
    addresses = _elastic_addresses(model, mujoco, names)
    for index, name in enumerate(names):
        model.jnt_stiffness[addresses[name]["elastic_joint_id"]] = transmission.stiffness[index]
        model.dof_damping[addresses[name]["elastic_dof"]] = transmission.damping[index]
    _set_rotor_armature(model, mujoco, asset, np.asarray([addresses[n]["motor_dof"] for n in names]),
                        transmission.rotor_inertia)
    if model_setup is not None:
        model_setup(mujoco, model)
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)

    # Resolved once: integer index arrays used for fancy indexing instead of
    # a Python-level dict-of-dicts lookup and list comprehension every step.
    motor_qpos_idx = np.asarray([addresses[n]["motor_qpos"] for n in names], dtype=int)
    motor_dof_idx = np.asarray([addresses[n]["motor_dof"] for n in names], dtype=int)
    elastic_qpos_idx = np.asarray([addresses[n]["elastic_qpos"] for n in names], dtype=int)
    elastic_dof_idx = np.asarray([addresses[n]["elastic_dof"] for n in names], dtype=int)
    implicit = (
        _ImplicitLinkFriction(mujoco, model, [(int(m), int(e)) for m, e in zip(motor_dof_idx, elastic_dof_idx)])
        if implicit_friction and extras.link_friction is not None else None
    )
    transmission_error = extras.has_transmission_error
    # See run_mujoco_torque: only a controller that embeds friction
    # compensation has its friction subtraction held with the command.
    live_friction = not getattr(controller, "compensates_friction", True)

    q0, dq0, _ = trajectory(0.0)
    if initial_state is None:
        data.qpos[motor_qpos_idx] = q0
        data.qvel[motor_dof_idx] = dq0
    else:
        _set_elastic_initial_state(mujoco, model, data, initial_state, q0, dq0, {
            "motor_qpos": motor_qpos_idx, "motor_dof": motor_dof_idx,
            "elastic_qpos": elastic_qpos_idx, "elastic_dof": elastic_dof_idx})
    mujoco.mj_forward(model, data)

    grid = np.arange(0.0, trajectory.duration + 0.5 * time_step, time_step)
    rows: dict[str, list] = {key: [] for key in
                             ("q", "dq", "qm", "dqm", "tau", "ff", "fb", "tau_link", "ddq")}
    viewer = _open_viewer("mujoco", asset, trajectory, model, data) if visualize else None
    pacer = _ViewerPacer(viewer, time_step, realtime_scale)
    started = _time.perf_counter()
    command = solver_torque = None
    unstable = _mujoco_instability_indices(mujoco)
    dof_to_joint = {int(dof): f"{name} (motor)" for dof, name in zip(motor_dof_idx, names)}
    dof_to_joint.update({int(dof): f"{name} (elastic)" for dof, name in zip(elastic_dof_idx, names)})
    for index, sample_time in enumerate(grid):
        if not pacer.running():
            break
        # Checked for the step that just ended, so report the time it started at
        # (MuJoCo's own warning prints the same).
        _raise_on_mujoco_instability(mujoco, model, data, unstable,
                                     float(grid[index - 1]) if index else 0.0, dof_to_joint)
        motor_q = data.qpos[motor_qpos_idx].copy()
        motor_dq = data.qvel[motor_dof_idx].copy()
        elastic_q = data.qpos[elastic_qpos_idx].copy()
        elastic_dq = data.qvel[elastic_dof_idx].copy()
        link_q, link_dq = motor_q + elastic_q, motor_dq + elastic_dq
        if not (np.isfinite(link_q).all() and np.isfinite(link_dq).all()):
            raise RolloutDiverged(f"MuJoCo elastic rollout became non-finite at t={sample_time:.6f}s",
                                  kind="non_finite", time=float(sample_time))
        # tau_spring is measured from the true, continuous state every step
        # regardless of decimation -- it is the recorded label, not a control
        # signal, so it must never be held.
        if transmission_error:
            tau_spring = extras.spring_torque(
                elastic_q, elastic_dq, transmission.stiffness, transmission.damping,
                motor_position=motor_q, motor_velocity=motor_dq, record_states=True,
            )
        else:
            tau_spring = extras.spring_torque(
                elastic_q, elastic_dq, transmission.stiffness, transmission.damping, record_states=True,
            )
        if index % control_decimation == 0:
            # See run_mujoco_torque: the friction subtraction must be held
            # with the same (stale) command, not refreshed every step, or the
            # embedded friction-cancellation term in ``command.total``
            # uncancels into an undamped disturbance and diverges.  A
            # model-free controller embeds none, so its plant friction is
            # applied live below instead.
            measured_q, measured_dq = _sample(instrument, motor_q, motor_dq)
            command = controller(float(sample_time), measured_q, measured_dq, tau_spring)
            if not live_friction:
                solver_torque = command.total - friction.torque(motor_dq)
        if live_friction:
            solver_torque = command.total - friction.torque(motor_dq)
        # Plant effects, evaluated on the live state every step: link-side
        # friction acts on both coordinates (see PlantExtras.link_friction_torque),
        # the spring correction between rotor and link (and, with a
        # transmission error, its reaction on the rotor), the ripple only on
        # the motor.
        link_friction_torque = extras.link_friction_torque(link_dq)
        data.qfrc_applied[:] = 0.0
        if transmission_error:
            on_motor, on_elastic = extras.spring_forces(
                elastic_q, elastic_dq, motor_q, motor_dq, transmission.stiffness, transmission.damping,
            )
            data.qfrc_applied[motor_dof_idx] = (
                solver_torque + link_friction_torque + extras.ripple_torque(motor_q, effort_limit) + on_motor
            )
            data.qfrc_applied[elastic_dof_idx] = link_friction_torque + on_elastic
        else:
            data.qfrc_applied[motor_dof_idx] = (
                solver_torque + link_friction_torque + extras.ripple_torque(motor_q, effort_limit)
            )
            data.qfrc_applied[elastic_dof_idx] = (
                link_friction_torque + extras.spring_correction(elastic_q, transmission.stiffness)
            )
        mujoco.mj_forward(model, data)
        if implicit is not None:
            correction, acceleration = implicit.correction(data, extras.link_friction_slope(link_dq))
            data.qfrc_applied[:] += correction
            ddq = acceleration[motor_dof_idx] + acceleration[elastic_dof_idx]
        else:
            ddq = data.qacc[motor_dof_idx] + data.qacc[elastic_dof_idx]
        rows["q"].append(link_q)
        rows["dq"].append(link_dq)
        rows["qm"].append(motor_q)
        rows["dqm"].append(motor_dq)
        rows["tau"].append(command.total)
        rows["ff"].append(command.feedforward)
        rows["fb"].append(command.feedback)
        rows["tau_link"].append(tau_spring)
        rows["ddq"].append(ddq)
        if pacer.should_render(index):
            viewer.render(float(sample_time), link_q)
            pacer.pace()
        if index + 1 == len(grid):
            break
        mujoco.mj_step(model, data)
    _close_viewer(viewer)

    extra: dict[str, Any] = {"backend": "mujoco", "mode": "elastic",
                             "transmission_frequency_hz": float(np.max(transmission.natural_frequency())),
                             "wall_time": _time.perf_counter() - started}
    if instrument is not None:
        extra.update(instrument.history())
    return _result(
        grid[: len(rows["q"])], trajectory, names,
        rows["q"], rows["dq"], rows["tau"], rows["ff"], rows["fb"],
        q_motor=rows["qm"], dq_motor=rows["dqm"], tau_link=rows["tau_link"],
        ddq=np.asarray(rows["ddq"], dtype=float),
        extra=extra,
    )


def _set_elastic_initial_state(mujoco: Any, model: Any, data: Any, state: InitialState, q0: np.ndarray,
                               dq0: np.ndarray, indices: Mapping[str, np.ndarray]) -> None:
    """Write :class:`InitialState` into the elastic chain's coordinates: the
    motor joint carries ``theta``, the elastic joint ``e = q_link - theta =
    -delta``."""
    q_motor = q0 if state.q_motor is None else np.asarray(state.q_motor, dtype=float)
    dq_motor = dq0 if state.dq_motor is None else np.asarray(state.dq_motor, dtype=float)
    data.qpos[indices["motor_qpos"]] = q_motor
    data.qvel[indices["motor_dof"]] = dq_motor
    data.qpos[indices["elastic_qpos"]] = 0.0
    data.qvel[indices["elastic_dof"]] = 0.0
    deflection = state.deflection
    if callable(deflection):
        deflection = deflection(mujoco, model, data, indices)
    if deflection is not None:
        data.qpos[indices["elastic_qpos"]] = -np.asarray(deflection, dtype=float)
    if state.dq_link is not None:
        data.qvel[indices["elastic_dof"]] = np.asarray(state.dq_link, dtype=float) - dq_motor


@plant_rollout
def run_newton_elastic_torque(
    asset: AssetSpec,
    trajectory: MaterializedTrajectory,
    controller: TorqueLaw,
    transmission: TransmissionSpec,
    *,
    time_step: float = 0.0002,
    friction: FrictionModel | None = None,
    config: Mapping[str, Any] | None = None,
    check_step: bool = True,
    disable_contacts: bool = True,
    visualize: bool = False,
    realtime_scale: float = 1.0,
    solver_order: tuple[str, ...] = ("SolverMuJoCo", "SolverFeatherstone", "SolverSemiImplicit"),
    capture_graph: bool = True,
    control_decimation: int = 1,
    extras: "PlantExtras | None" = None,
    instrument: Any = None,
    implicit_friction: bool = False,
) -> dict[str, Any]:
    """Torque-driven rollout of a series-elastic chain in Newton.

    Unlike the rigid path, this one defaults to ``SolverMuJoCo``.  Newton's
    reduced-coordinate and semi-implicit solvers both diverge within a few
    milliseconds on the doubled-degree-of-freedom elastic chain, at every
    transmission-body size and time step tried, so they are not usable here.

    ``SolverMuJoCo`` runs MuJoCo's engine under Newton's API, so an elastic
    Newton rollout is **not** an independent check on the MuJoCo one.  The
    result reports this as ``independent_of_mujoco``; only the rigid path
    gives a genuinely independent second opinion.
    """
    from .generic_newton_runner import (
        ElasticTransmissionParams, _as_numpy, _new_solver, build_elastic_model,
    )
    from .plant_extras import NO_EXTRAS

    _reject_newton_rotor_coupling(asset)
    extras = NO_EXTRAS if extras is None else extras
    _refuse_newton_implicit(implicit_friction, extras)
    if control_decimation < 1:
        raise ValueError("control_decimation must be >= 1")
    if tuple(trajectory.joint_names) != tuple(asset.joint_names):
        raise ValueError("Trajectory joint_names must match asset active_joints exactly")
    if check_step:
        transmission.require_stable_step(time_step)
    live_friction = not getattr(controller, "compensates_friction", True)
    transmission_error = extras.has_transmission_error
    names = tuple(asset.joint_names)
    friction = FrictionModel.from_asset(asset) if friction is None else friction
    effort_limit = np.asarray(
        [joint.effort if joint.effort is not None else np.inf for joint in asset.resolve_active_joints()],
        dtype=float,
    )
    transmissions = {
        name: ElasticTransmissionParams(
            stiffness=float(transmission.stiffness[index]),
            damping=float(transmission.damping[index]),
            # The motor joint is driven purely by the injected torque.
            motor_stiffness=0.0, motor_damping=0.0,
            intermediate_mass=transmission.intermediate_mass,
        )
        for index, name in enumerate(names)
    }
    built = build_elastic_model(
        asset, transmissions,
        gravity=tuple((config or {}).get("gravity", asset.gravity)),
        intermediate_mass=transmission.intermediate_mass,
        # The transmission body is a kinematic placeholder only; its rotor
        # inertia is applied as joint armature, so keep its extent negligible.
        intermediate_size=float((config or {}).get("intermediate_size", 1.0e-3)),
        body_overrides=dict(config or {}).get("body_overrides", {}),
    )
    from .generic_newton_runner import _require_newton

    _wp, newton = _require_newton()
    model = built.model
    motor_dofs = [built.dof_index[name].motor_qd for name in names]
    _neutralize_newton_dofs(model, motor_dofs)
    _set_newton_armature(model, motor_dofs, transmission.rotor_inertia)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    if not hasattr(control, "joint_f"):
        raise RuntimeError("This Newton build does not expose Control.joint_f for torque control")
    solver = _new_solver(model, newton, order=solver_order)
    step = _NewtonStep(model, solver, enabled=capture_graph and disable_contacts)
    contacts = model.contacts()
    direct = tuple(cls for cls in (getattr(newton.solvers, "SolverMuJoCo", None),
                                   getattr(newton.solvers, "SolverFeatherstone", None)) if cls is not None)
    needs_ik = not isinstance(solver, direct) if direct else True

    # Resolved once: integer index arrays used for fancy indexing instead of
    # a per-step, per-joint dict-of-namedtuples lookup.
    motor_q_idx = np.asarray([built.dof_index[n].motor_q for n in names], dtype=int)
    motor_qd_idx = np.asarray([built.dof_index[n].motor_qd for n in names], dtype=int)
    elastic_q_idx = np.asarray([built.dof_index[n].elastic_q for n in names], dtype=int)
    elastic_qd_idx = np.asarray([built.dof_index[n].elastic_qd for n in names], dtype=int)

    q0, dq0, _ = trajectory(0.0)
    initial_q = _as_numpy(state_in.joint_q).reshape(-1)
    initial_dq = _as_numpy(state_in.joint_qd).reshape(-1)
    initial_q[motor_q_idx] = q0
    initial_q[elastic_q_idx] = 0.0
    initial_dq[motor_qd_idx] = dq0
    initial_dq[elastic_qd_idx] = 0.0
    state_in.joint_q.assign(initial_q.astype("float32"))
    state_in.joint_qd.assign(initial_dq.astype("float32"))
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    grid = np.arange(0.0, trajectory.duration + 0.5 * time_step, time_step)
    buffer = np.zeros(model.joint_dof_count, dtype=np.float32)
    rows: dict[str, list] = {key: [] for key in ("q", "dq", "qm", "dqm", "tau", "ff", "fb", "tau_link")}
    viewer = _open_viewer("newton", asset, trajectory, model) if visualize else None
    pacer = _ViewerPacer(viewer, time_step, realtime_scale)
    started = _time.perf_counter()
    command = None
    for index, sample_time in enumerate(grid):
        if not pacer.running():
            break
        state_q = _as_numpy(state_in.joint_q).reshape(-1)
        state_dq = _as_numpy(state_in.joint_qd).reshape(-1)
        # No explicit dtype cast here, matching the original list-comprehension
        # + np.asarray(...) (no dtype=) construction: it inferred float32 from
        # state_q/state_dq's own dtype, and a cast to float64 here would be a
        # silent precision change relative to that.
        motor_q = state_q[motor_q_idx]
        motor_dq = state_dq[motor_qd_idx]
        elastic_q = state_q[elastic_q_idx]
        elastic_dq = state_dq[elastic_qd_idx]
        link_q, link_dq = motor_q + elastic_q, motor_dq + elastic_dq
        if not (np.isfinite(link_q).all() and np.isfinite(link_dq).all()):
            raise RolloutDiverged(f"Newton elastic rollout became non-finite at t={sample_time:.6f}s",
                                  kind="non_finite", time=float(sample_time))
        # tau_spring is measured every step regardless of decimation -- see
        # run_mujoco_elastic_torque.
        if transmission_error:
            tau_spring = extras.spring_torque(
                elastic_q, elastic_dq, transmission.stiffness, transmission.damping,
                motor_position=motor_q, motor_velocity=motor_dq, record_states=True,
            )
        else:
            tau_spring = extras.spring_torque(
                elastic_q, elastic_dq, transmission.stiffness, transmission.damping, record_states=True,
            )
        if index % control_decimation == 0:
            # See run_mujoco_torque: hold the friction subtraction with the
            # same (stale) command, not the current motor_dq, or the embedded
            # friction-cancellation term in ``command.total`` uncancels into
            # an undamped disturbance and diverges.
            measured_q, measured_dq = _sample(instrument, motor_q, motor_dq)
            command = controller(float(sample_time), measured_q, measured_dq, tau_spring)
            if not live_friction:
                solver_torque = command.total - friction.torque(motor_dq)
        if live_friction:
            solver_torque = command.total - friction.torque(motor_dq)
        # See run_mujoco_elastic_torque for why link-side friction loads both
        # coordinates while the spring correction and the ripple load one each.
        link_friction_torque = extras.link_friction_torque(link_dq)
        rows["q"].append(link_q)
        rows["dq"].append(link_dq)
        rows["qm"].append(motor_q)
        rows["dqm"].append(motor_dq)
        rows["tau"].append(command.total)
        rows["ff"].append(command.feedforward)
        rows["fb"].append(command.feedback)
        rows["tau_link"].append(tau_spring)
        if index + 1 == len(grid):
            break
        buffer.fill(0.0)
        if transmission_error:
            on_motor, on_elastic = extras.spring_forces(
                elastic_q, elastic_dq, motor_q, motor_dq, transmission.stiffness, transmission.damping,
            )
            buffer[motor_qd_idx] = (
                solver_torque + link_friction_torque + extras.ripple_torque(motor_q, effort_limit) + on_motor
            )
            buffer[elastic_qd_idx] = link_friction_torque + on_elastic
        else:
            buffer[motor_qd_idx] = (
                solver_torque + link_friction_torque + extras.ripple_torque(motor_q, effort_limit)
            )
            buffer[elastic_qd_idx] = (
                link_friction_torque + extras.spring_correction(elastic_q, transmission.stiffness)
            )
        control.joint_f.assign(buffer)
        state_in.clear_forces()
        if not disable_contacts:
            model.collide(state_in, contacts)
        step(state_in, state_out, control, contacts, float(grid[index + 1] - sample_time))
        if needs_ik:
            newton.eval_ik(model, state_out, state_out.joint_q, state_out.joint_qd)
        if pacer.should_render(index):
            viewer.render(float(sample_time), state_out, link_q)
            pacer.pace()
        state_in, state_out = state_out, state_in
    _close_viewer(viewer)

    extra = {"backend": "newton", "mode": "elastic", "solver": type(solver).__name__,
             "independent_of_mujoco": type(solver).__name__ != "SolverMuJoCo",
             "transmission_frequency_hz": float(np.max(transmission.natural_frequency())),
             "wall_time": _time.perf_counter() - started}
    if instrument is not None:
        extra.update(instrument.history())
    return _result(
        grid[: len(rows["q"])], trajectory, names,
        rows["q"], rows["dq"], rows["tau"], rows["ff"], rows["fb"],
        q_motor=rows["qm"], dq_motor=rows["dqm"], tau_link=rows["tau_link"],
        extra=extra,
    )


def _set_newton_armature(model: Any, dofs: list[int], inertia: np.ndarray) -> None:
    """Add the reflected rotor inertia to the motor degrees of freedom."""
    array = getattr(model, "joint_armature", None)
    if array is None:
        raise RuntimeError("This Newton build does not expose Model.joint_armature")
    values = (array.numpy() if hasattr(array, "numpy") else np.asarray(array)).copy()
    for index, dof in enumerate(dofs):
        values[dof] = float(inertia[index])
    array.assign(values)


def _neutralize_newton_dofs(model: Any, dofs: list[int]) -> None:
    """Zero friction/armature everywhere and the PD gains on ``dofs`` only.

    The elastic joints keep their ``target_ke``/``target_kd``: that is how the
    Newton builder represents the transmission spring.  Only the motor joints
    must be freed, so the injected torque is the sole motor-side input.
    """
    import numpy as _np

    for field in ("joint_friction", "joint_armature"):
        array = getattr(model, field, None)
        if array is None:
            continue
        values = array.numpy() if hasattr(array, "numpy") else _np.asarray(array)
        array.assign(_np.zeros_like(values))
    for field in ("joint_target_ke", "joint_target_kd"):
        array = getattr(model, field, None)
        if array is None:
            continue
        values = (array.numpy() if hasattr(array, "numpy") else _np.asarray(array)).copy()
        for dof in dofs:
            values[dof] = 0.0
        array.assign(values)


def neutralize_newton_passive(model: Any) -> None:
    """Zero Newton's joint friction, armature and built-in PD gains.

    Newton's URDF importer puts ``<dynamics damping>`` into ``joint_target_kd``
    — a controller gain, not a passive force — so leaving it in place would
    silently add a PD loop on top of the injected torque.
    """
    import numpy as _np

    for field in ("joint_friction", "joint_armature", "joint_target_ke", "joint_target_kd"):
        array = getattr(model, field, None)
        if array is None:
            continue
        values = array.numpy() if hasattr(array, "numpy") else _np.asarray(array)
        array.assign(_np.zeros_like(values))
