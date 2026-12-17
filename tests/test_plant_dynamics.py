"""Gear backlash, LuGre link friction and their logged states (``plant_extras``), and how a config asks for them.

Until this module the plan4ari-dynid-bench ladder injected the two effects at run time
(``tools/erd_build_variant.py``); the laws and the resampling are the same, and its
rungs R8a/R8b/R9 rebuild identically from the config keys tested here.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from elastic_sim.dataset_config import load_config  # noqa: E402
from elastic_sim.dataset_worklist import plant_extras_for_bag  # noqa: E402
from elastic_sim.identification import FrictionModel  # noqa: E402
from elastic_sim.plant_extras import (  # noqa: E402
    LuGre, PlantExtras, StiffnessNonlinearity, TransmissionError, attach_states, backlash_gap, deadzone, lugre_step, plant_rollout,
    state_columns,
)

R7_CONFIG = ROOT / "config" / "identification" / "kuka_lbr_iiwa_14_r820_table_drive_round7_nopayload.yaml"


def test_lugre_reaches_the_static_law_when_sliding():
    z, v = np.zeros(2), np.array([0.5, -0.5])
    for _ in range(2000):
        z, F = lugre_step(z, v, Fc=2.0, s2=0.1, h=2.5e-4)
    np.testing.assert_allclose(F, np.sign(v) * 2.0 + 0.1 * v, rtol=1e-6)


def test_deadzone_and_gap():
    e = np.array([-3e-4, -1e-4, 0.0, 1e-4, 3e-4])
    np.testing.assert_allclose(deadzone(e, 4e-4), [-1e-4, 0, 0, 0, 1e-4], atol=1e-15)
    np.testing.assert_array_equal(backlash_gap(e, 4e-4), [0, 1, 1, 1, 0])


def test_backlash_bends_the_spring_curve():
    curve = StiffnessNonlinearity(breakpoints=(1e-3,), factors=(0.5, 1.0))
    with_gap = replace(curve, backlash=(4e-4,))
    assert curve.is_linear is False and with_gap.is_linear is False
    assert StiffnessNonlinearity(backlash=(4e-4,)).is_linear is False
    e, k = np.array([[-3e-3, 1e-4, 2e-3]]), np.array([[1e4, 1e4, 1e4]])
    np.testing.assert_array_equal(with_gap.torque(e, k), curve.torque(deadzone(e, 4e-4), k))
    per_joint = StiffnessNonlinearity(backlash=(0.0, 4e-4, 1e-3))
    np.testing.assert_allclose(per_joint.torque(np.full(3, 4e-4), np.ones(3)), [4e-4, 2e-4, 0.0])


def test_backlash_logged_once_per_step_with_a_transmission_error():
    # With a transmission error the spring is evaluated twice per physics step:
    # the runners' label call and spring_forces.  Only the label is recorded.
    extras = PlantExtras(stiffness_nonlinearity=StiffnessNonlinearity(backlash=(4e-4,)),
                         transmission_error=TransmissionError(amplitude=(1e-4,), order=(2.0,), phase=(0.0,)),
                         log_states=True)
    stiffness, damping, zeros = np.ones(2), np.zeros(2), np.zeros(2)
    extras.begin_rollout(1e-3)
    for k in range(5):
        e, theta = np.array([k * 2e-4, -3e-4]), np.array([0.1 * k, 0.2])
        extras.spring_torque(e, zeros, stiffness, damping, motor_position=theta, motor_velocity=zeros,
                             record_states=True)
        extras.spring_forces(e, zeros, theta, zeros, stiffness, damping)
    messages = []
    result = extras.end_rollout({"time": np.arange(5) * 1e-3}, warn=messages.append)
    assert messages == []
    assert sorted(result["plant_states"]) == ["backlash_eff", "backlash_gap"]
    assert result["plant_states"]["backlash_gap"].shape == (5, 2)


def test_rollout_logs_states_and_resets_lugre():
    extras = PlantExtras(link_friction=FrictionModel(np.full(2, 0.1), np.full(2, 2.0)),
                         stiffness_nonlinearity=StiffnessNonlinearity(backlash=(4e-4,)),
                         link_friction_lugre=LuGre(), log_states=True)
    seen = []

    @plant_rollout
    def run(*, extras, time_step):
        seen.append(extras.state.z)
        for k in range(4):
            extras.link_friction_torque(np.array([0.5, -0.5]))
            extras.spring_torque(np.array([k * 1e-4, -3e-4]), np.zeros(2), np.ones(2), np.zeros(2),
                                 record_states=True)
        return {"time": np.arange(4) * time_step}

    first = run(extras=extras, time_step=1e-3)
    second = run(extras=extras, time_step=1e-3)
    assert seen == [None, None]                                   # a fresh bristle state per rollout
    assert sorted(first["plant_states"]) == ["backlash_eff", "backlash_gap", "lugre_F", "lugre_z"]
    for key in first["plant_states"]:
        np.testing.assert_array_equal(first["plant_states"][key], second["plant_states"][key])
    np.testing.assert_array_equal(first["plant_states"]["backlash_gap"][:, 0], [1, 1, 0, 0])
    assert extras.state.h == 1e-3 and not extras.state.log.active
    # Outside a rollout nothing is recorded.
    extras.link_friction_torque(np.zeros(2))
    assert extras.state.log.rows == {}


def test_attach_and_resample_states():
    time = np.arange(8) * 0.25e-3
    states = {"lugre_z": np.column_stack([np.arange(8.0), -np.arange(8.0)]),
              "backlash_gap": np.column_stack([np.arange(8) % 2, np.zeros(8)]).astype(float),
              "extra": np.zeros((3, 1))}
    messages = []
    result = attach_states({"time": time}, states, warn=messages.append)
    assert sorted(result["plant_states"]) == ["backlash_gap", "lugre_z"] and len(messages) == 1
    frame = state_columns(pd.DataFrame({"t": [0.0, 0.5e-3, 1.0e-3, 1.6e-3]}), result)
    np.testing.assert_allclose(frame["lugre_z0"], [0, 2, 4, 6.4])
    np.testing.assert_array_equal(frame["backlash_gap0"], [0, 0, 0, 0])   # nearest physics steps 0, 2, 4, 6


def _config(tmp_path, edit):
    raw = yaml.safe_load(R7_CONFIG.read_text())
    edit(raw)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path, check_bounds=False)


def test_config_keys_reach_the_bag_plant(tmp_path):
    def edit(raw):
        extras = raw["simulation"]["plant_extras"]
        extras["backlash"] = {"width": 2.9e-4}
        extras["link_friction"]["law"] = "lugre"
        extras["link_friction"]["lugre"] = {"zss": 2e-4}
    config = _config(tmp_path, edit)
    sampling = config.plant_extras
    assert sampling.backlash_width == (2.9e-4,) and sampling.link_friction_law == "lugre"
    assert sampling.link_friction_lugre == LuGre(zss=2e-4) and sampling.logs_states
    n = 7
    bag = plant_extras_for_bag(sampling, n, config.seed, 1, robot="e00", stiffness=np.full(n, 1e4),
                               effort=np.full(n, 100.0))
    assert bag.stiffness_nonlinearity.backlash == (2.9e-4,) and bag.link_friction_lugre.zss == 2e-4
    assert bag.log_states and bag.is_dynamic
    rigid = plant_extras_for_bag(sampling, n, config.seed, 1, robot="rigid")
    assert rigid.stiffness_nonlinearity is None                   # no spring, so no gap either
    off = _config(tmp_path, lambda raw: raw["simulation"]["plant_extras"].update(log_states=False,
                                                                                 backlash={"width": 1e-4}))
    assert not off.plant_extras.logs_states


def test_unknown_keys_and_bad_values_are_refused(tmp_path):
    with pytest.raises(ValueError, match="lugre"):
        _config(tmp_path, lambda raw: raw["simulation"]["plant_extras"]["link_friction"].update(
            law="lugre", lugre={"stribeck": 1.0}))
    with pytest.raises(ValueError, match="law"):
        _config(tmp_path, lambda raw: raw["simulation"]["plant_extras"]["link_friction"].update(law="dahl"))
    with pytest.raises(ValueError, match="backlash"):
        _config(tmp_path, lambda raw: raw["simulation"]["plant_extras"].update(backlash={"width": -1e-4}))


def test_allow_feedforward_lifts_only_the_controller_check(tmp_path):
    def gravity(raw, allow):
        raw["simulation"]["controller"]["mode"] = "pd_gravity"
        if allow:
            raw["simulation"]["controller"]["allow_feedforward"] = True
    with pytest.raises(ValueError, match="round 6 production is 'pd'"):   # load_config runs require_round6
        _config(tmp_path, lambda raw: gravity(raw, False))
    config = _config(tmp_path, lambda raw: gravity(raw, True))
    assert config.controller.mode == "pd_gravity" and config.controller.allow_feedforward

    def gravity_and_bad_loop(raw):
        gravity(raw, True)
        raw["simulation"]["controller"]["loop"] = "physics_step"
    with pytest.raises(ValueError, match="sample_rate"):                   # every other rule still holds
        _config(tmp_path, gravity_and_bad_loop)
