"""Rotor coupling (``rotor_coupling`` in the asset YAML): a rotor that turns with a sum of joints.

A parallelogram arm (COMAU NJ110) drives the absolute forearm angle with its axis-3 motor, so that rotor's
reflected inertia enters ``M_22``, ``M_23`` and ``M_33`` (``C^T diag(J) C``) and not just ``M_33``.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.join(_REPO, "src"))

from elastic_sim.assets import AssetRegistry
from elastic_sim.generic_mujoco_runner import _build_model, _elastic_addresses, _joint_addresses
from elastic_sim.materialized import MaterializedTrajectory
from elastic_sim.torque_runners import (
    SeaMotorController, TransmissionSpec, _set_rotor_armature, neutralize_mujoco_passive, rotor_coupling_matrix,
    TorqueCommand, rotor_inertia_matrix, rotor_tendons, run_mujoco_elastic_torque, run_mujoco_torque,
)

ROTOR = np.array([3.0, 5.0, 2.0, 0.4, 0.3, 0.2])


@pytest.fixture(scope="module")
def ur10():
    return AssetRegistry.for_repository(_REPO).load("ur10")


@pytest.fixture(scope="module")
def coupled(ur10):
    """The UR10 with its elbow rotor turning at shoulder_lift + elbow, as the NJ110's axis 3."""
    return replace(ur10, metadata={**ur10.metadata, "rotor_coupling": {
        "elbow_joint": {"shoulder_lift_joint": 1.0, "elbow_joint": 1.0}}})


def _mass_matrix(model, qpos_idx, dof_idx, q):
    data = mujoco.MjData(model)
    data.qpos[qpos_idx] = q
    mujoco.mj_forward(model, data)
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, full, data.qM)
    return full[np.ix_(dof_idx, dof_idx)]


def test_coupling_matrix_and_rotor_inertia(ur10, coupled):
    assert np.array_equal(rotor_coupling_matrix(ur10), np.eye(6))
    assert np.allclose(rotor_inertia_matrix(ur10, ROTOR), np.diag(ROTOR))
    expected = np.diag(ROTOR)
    expected[1, 1] += ROTOR[2]
    expected[1, 2] = expected[2, 1] = ROTOR[2]
    assert np.allclose(rotor_inertia_matrix(coupled, ROTOR), expected)
    assert rotor_tendons(ur10) == {}
    assert rotor_tendons(coupled, "motor__") == {
        "rotor__elbow_joint": {"motor__shoulder_lift_joint": 1.0, "motor__elbow_joint": 1.0}}


@pytest.mark.parametrize("rotor_coupling", [
    {"nope": {"elbow_joint": 1.0}},
    {"elbow_joint": {"nope": 1.0, "elbow_joint": 1.0}},
    {"elbow_joint": {"shoulder_lift_joint": 1.0}},
    ["elbow_joint"],
])
def test_bad_declarations_are_refused(ur10, rotor_coupling):
    with pytest.raises(ValueError):
        replace(ur10, metadata={**ur10.metadata, "rotor_coupling": rotor_coupling}).rotor_coupling()


def test_rigid_chain_mass_matrix_carries_the_coupled_rotor(ur10, coupled):
    q = np.array([0.1, -1.2, 1.3, -0.4, 0.5, 0.2])
    matrices = []
    for asset, tendons in ((ur10, None), (coupled, rotor_tendons(coupled))):
        model, _ = _build_model(asset, mujoco, 1e-3, tendons=tendons)
        neutralize_mujoco_passive(model)
        active = _joint_addresses(model, mujoco, tuple(asset.joint_names))
        qpos_idx = np.array([a for a, _ in active])
        dof_idx = np.array([b for _, b in active])
        if tendons is not None:
            _set_rotor_armature(model, mujoco, asset, dof_idx, ROTOR)
        matrices.append(_mass_matrix(model, qpos_idx, dof_idx, q))
    bare, with_rotors = matrices
    assert np.allclose(with_rotors - bare, rotor_inertia_matrix(coupled, ROTOR), atol=1e-9)


def test_elastic_chain_puts_the_coupled_rotor_on_the_motor_dofs(coupled):
    names = tuple(coupled.joint_names)
    transmission = TransmissionSpec.from_damping_ratio(np.full(6, 1e4), np.full(6, 0.1), ROTOR,
                                                       link_inertia=np.ones(6))
    model, _ = _build_model(coupled, mujoco, 1e-4, elastic_transmissions=transmission.as_mapping(names),
                            tendons=rotor_tendons(coupled, "motor__"))
    neutralize_mujoco_passive(model)
    addresses = _elastic_addresses(model, mujoco, names)
    motor_dofs = np.array([addresses[n]["motor_dof"] for n in names])
    _set_rotor_armature(model, mujoco, coupled, motor_dofs, ROTOR)
    assert model.dof_armature[motor_dofs[2]] == 0.0
    assert np.allclose(model.dof_armature[motor_dofs[[0, 1, 3, 4, 5]]], ROTOR[[0, 1, 3, 4, 5]])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, full, data.qM)
    tendon = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, "rotor__elbow_joint")
    assert model.tendon_armature[tendon] == ROTOR[2]
    # The motor joints of axes 2 and 3 are serial, so motor 3's DOF also moves with motor 2's: the coupled
    # rotor appears on both and on their cross term.
    m22, m23, m33 = (full[motor_dofs[i], motor_dofs[j]] for i, j in ((1, 1), (1, 2), (2, 2)))
    model.tendon_armature[tendon] = 0.0
    mujoco.mj_forward(model, data)
    plain = np.zeros_like(full)
    mujoco.mj_fullM(model, plain, data.qM)
    assert np.isclose(m22 - plain[motor_dofs[1], motor_dofs[1]], ROTOR[2])
    assert np.isclose(m23 - plain[motor_dofs[1], motor_dofs[2]], ROTOR[2])
    assert np.isclose(m33 - plain[motor_dofs[2], motor_dofs[2]], ROTOR[2])


def test_runners_build_the_coupled_rotor(coupled):
    names = tuple(coupled.joint_names)
    q0 = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    time = np.arange(0.0, 0.0105, 0.001)
    trajectory = MaterializedTrajectory(time=time, position=np.tile(q0, (len(time), 1)),
                                        velocity=np.zeros((len(time), 6)), joint_names=names)
    seen = {}

    def capture(_mujoco, model):
        tendon = _mujoco.mj_name2id(model, _mujoco.mjtObj.mjOBJ_TENDON, "rotor__elbow_joint")
        seen.setdefault("armature", []).append(float(model.tendon_armature[tendon]))

    zero = lambda t, q, dq, *rest: TorqueCommand(total=np.zeros(6), feedforward=np.zeros(6),  # noqa: E731
                                                 feedback=np.zeros(6))
    run_mujoco_torque(coupled, trajectory, zero, time_step=1e-3, armature=ROTOR, model_setup=capture)
    transmission = TransmissionSpec.from_damping_ratio(np.full(6, 1e5), np.full(6, 0.1), ROTOR,
                                                       link_inertia=np.ones(6))
    run_mujoco_elastic_torque(coupled, trajectory, zero, transmission, time_step=1e-4, check_step=False,
                              model_setup=capture)
    assert seen["armature"] == [ROTOR[2], ROTOR[2]]
    controller = SeaMotorController(coupled, trajectory, transmission)
    assert np.allclose(controller._rotor, rotor_inertia_matrix(coupled, ROTOR))
