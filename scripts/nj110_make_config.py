"""Generate ``elastic_robot_sim`` schema-3 YAML configs for the COMAU NJ110 plant ladders.

Transforms ``config/sim_ladder/iiwa_R6.yaml`` into ``assets/robots/comau_nj110/ladder/nj110_<rung>.yaml``
using the identified COMAU NJ110 asset (``assets/robots/comau_nj110``). The NJ110 and N-220 rungs carry numbers derived
from COMAU data (consortium-internal), so they are written into the private assets submodule
(``assets/robots/<asset>/ladder/``), never into this repository:
- **Transmission stiffness ``K_j``**: sized from the diagonal mass matrix
  ``M_jj(q0)`` at median pose ``q0`` via ``K_j = M_jj(q0) * (2 pi f_j)^2`` to
  place link-side elastic modes at ``[10, 10, 12, 18, 22, 28]`` Hz (typical
  heavy industrial robot resonances).
- **Reflected rotor inertia**: from ``identified.json`` (``Jm * Kr^2``),
  multiplied by ``ROTOR_SCALE = 5.0`` in the ``--m`` (M1..M10) ladder after
  controller recalibration showed the high-``K_t`` scale prevents rotor dither.
- **Controller**: ``pd_gravity`` (industrial heavy arms require gravity
  feedforward), declared with ``simulation.controller.allow_feedforward: true``; gate 1 still
  refuses the file, so build with ``elastic_robot_sim``'s ``scripts/build_round6.py ... --refusal-ok``.
- **Sampling rate**: 500 Hz (``dt = 2 ms``), matching COMAU ``id_moddyn`` logs.

COMAU N-220-2.7 (``--robot n220``)
---------------------------------
Same recipe on the SimReady asset ``assets/robots/comau_n220`` (plan4ari-dynid-bench ``tools/simready_make_asset.py``), which has no
motor data. Assumptions, all scaled from the NJ110 so that the ratios that shape the dynamics are kept:
- reflected rotor inertia: NJ110 datasheet value ``J_m K_r^2`` (the ``<transmission>`` elements of the NJ110 URDF:
  ``comau_motor_data.json`` and the run-in gear ratios) times ``M_jj,N220(q0) / M_jj,NJ110(q0)`` (same rotor-to-link inertia ratio). The identified NJ110 value is
  not used: on axis 1 it is two orders of magnitude below the datasheet one, and with it the rotor-sized PD gains
  fail the sag gate on axis 1 of the N-220;
- motor Coulomb friction: the NJ110 fraction of the effort limit (applied to the N-220 published limits);
- link friction after the gear: half of that Coulomb level, viscous ``0.002 x`` effort as for the NJ110;
- transmission-error order: the NJ110 median gear ratio.
Output ``assets/robots/comau_n220/ladder/n220_<rung>.yaml``.

Usage
-----
    .venv/bin/python scripts/nj110_make_config.py        # N-ladder (N1, N3, N4, N6, N4m; rotor x1)
    .venv/bin/python scripts/nj110_make_config.py --m    # M-ladder (M1, M3, M4, M6, M4m, M10; rotor x5)
    .venv/bin/python scripts/nj110_make_config.py --robot n220 N1 N4 N6   # N-220 rungs (subset of the N-ladder)
    .venv/bin/python scripts/nj110_make_config.py --datasheet N1 N4 N6    # NJ110 N1d, N4d, N6d: datasheet rotor inertia

``--datasheet`` (NJ110 only) replaces the identified reflected rotor inertia with the COMAU datasheet value
``J_m K_r^2`` from the URDF ``<transmission>`` elements and appends ``d`` to the rung name. On axis 1 the fit cannot
separate rotor and link 1 (same regressor): the asset moves the COMAU rotor inertia out of link 1, sum unchanged.

Which committed files this script reproduces
--------------------------------------------
On the current assets it reproduces ``n220_N1/N4/N6`` and ``nj110_N1d/N4d/N6d`` exactly (header comment aside).
``nj110_N1..N6, N4m`` and ``M*`` were generated on 2026-12-01 from an earlier NJ110 asset (before the URDF
transmissions and the COMAU-torque-constant refit); rerunning ``--m`` or the plain N-ladder now gives different
stiffness, rotor inertia and Coulomb fraction, so do not regenerate them over the committed files.  ``N6r``, ``N7*``
and ``N7r`` were derived by hand from ``N6`` (controller recalibration, plan4ari-dynid-bench d712b7a).

History: written in plan4ari-dynid-bench (``tools/nj110_make_config.py``, A. Scibilia), moved here with the ladder
YAMLs on 2026-12-17 (the NJ110 and N-220 YAMLs moved on to the assets repository on 2026-12-18); the joint-space mass matrix now comes from Pinocchio (``pin.crba``) instead of dynid-bench's
NumPy RNEA.
"""
import json
import os
import re
import sys

import numpy as np

import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from elastic_sim.assets import AssetRegistry  # noqa: E402
from elastic_sim.identification import build_model  # noqa: E402

LADDER = os.path.join(ROOT, 'config', 'sim_ladder')                                    # iiwa_R6.yaml (the base)
DRAKE = '{http://drake.mit.edu}'

ROBOTS = dict(nj110=('comau_nj110', 'COMAU NJ110'), n220=('comau_n220', 'COMAU N-220-2.7'))
ROBOT = sys.argv[sys.argv.index('--robot') + 1] if '--robot' in sys.argv else 'nj110'
ASSET, LABEL = ROBOTS[ROBOT]
DATASHEET = ROBOT != 'nj110' or '--datasheet' in sys.argv


def mass_diag(name, rotor=False):
    """Asset limits and diagonal of the joint-space mass matrix ``M_jj`` at the asset's ``q0`` (and, with ``rotor``,
    the rotor inertia ``J_m K_r^2`` declared in the URDF transmissions)."""
    a = os.path.join(ROOT, 'assets', 'robots', name)
    lim = json.load(open(os.path.join(a, 'limits.json')))
    asset = AssetRegistry.for_repository(ROOT).load(name)
    pin, model, data = build_model(asset)
    M = np.diag(np.asarray(pin.crba(model, data, np.array(lim['q0'], dtype=float))))
    return (lim, M, transmission_rotor(asset)) if rotor else (lim, M)


def transmission_rotor(asset):
    """Reflected rotor inertia ``J_m K_r^2`` per active joint from the URDF ``<transmission>`` elements (Drake
    ``<drake:rotor_inertia>``, gear ratio from ``<drake:gear_ratio>`` or ROS ``<mechanicalReduction>``); 0 without."""
    joints = list(asset.joint_names)
    rotor = np.zeros(len(joints))
    for t in ET.parse(asset.urdf_path).getroot().findall('transmission'):
        jn = t.find('joint')
        if jn is None or jn.get('name') not in joints:
            continue
        k, act = joints.index(jn.get('name')), t.find('actuator')
        red = act.find('mechanicalReduction') if act is not None else None
        red = t.find('mechanicalReduction') if red is None else red     # (an Element without children is falsy)
        jm = act.find(DRAKE + 'rotor_inertia') if act is not None else None
        gr = act.find(DRAKE + 'gear_ratio') if act is not None else None
        if jm is not None:
            kr = float(gr.get('value')) if gr is not None else float(red.text)
            rotor[k] = float(jm.get('value')) * kr ** 2
    return rotor


# Evaluate diagonal link inertia M(q0) of the URDF to size nominal transmission stiffnesses K
J = json.load(open(os.path.join(ROOT, 'assets', 'robots', 'comau_nj110', 'identified.json')))
L, Mjj = mass_diag(ASSET)
f_mode = np.array([10.0, 10.0, 12.0, 18.0, 22.0, 28.0])
K = Mjj * (2 * np.pi * f_mode) ** 2

# Scale factor for M-ladder: controller calibration (N6r) showed real COMAU dynamics align with 5x reflected rotor inertia
ROTOR_SCALE = 5.0
Jr = np.clip(np.array(J['reflected_rotor_inertia_joint_kgm2']), 0.5, None)
L_nj110, Mjj_nj110, rotor_nj110 = mass_diag('comau_nj110', rotor=True)
coul_link = np.abs(np.array(J['motor_coulomb_Nm']) * np.array(J['gear_ratio']))      # NJ110 motor Coulomb at the joint
coul_frac = float(np.median(coul_link / np.array(L_nj110['effort'])))
eff = np.array(L['effort'])
if DATASHEET:
    # NJ110 URDF transmissions: COMAU J_m times the run-in gear ratios squared (link-1 I_zz already net of it)
    Jr = rotor_nj110 * Mjj / Mjj_nj110
if ROBOT != 'nj110':
    coul_link = coul_frac * eff                   # same Coulomb fraction of the effort limit
fmt = lambda v: '[' + ', '.join('%.4g' % x for x in v) + ']'

BASE = open(os.path.join(LADDER, 'iiwa_R6.yaml')).read()


def block_remove(s, key, indent):
    """Remove an indented YAML mapping block ``<indent spaces><key>:`` and all deeper-indented child lines."""
    out, skip = [], False
    for l in s.split('\n'):
        if re.match(r'^%s%s:' % (' ' * indent, key), l):
            skip = True
            continue
        if skip and (l.strip() == '' or l.startswith(' ' * (indent + 1))):
            continue
        skip = False
        out.append(l)
    return '\n'.join(out)


def make(rung, desc, extras=(), link_friction=False, noise=False, motor_friction=True, rotor_scale=1.0, te_amp=5.0e-5,
         quant=5.0e-8):
    """Substitute NJ110 priors and per-rung plant effects into the base YAML template and save ``nj110_<rung>.yaml``."""
    s = BASE
    s = re.sub(r'^# dynbench sim ladder.*?\n(?=schema_version)', '', s, flags=re.S)
    s = s.replace('asset: kuka_lbr_iiwa_14_r820_table\n', 'asset: %s\n' % ASSET)
    # Industrial heavy arms require gravity feedforward (C5G); model-free PD fails the sag gate
    s = s.replace('    mode: pd\n', '    mode: pd_gravity\n    allow_feedforward: true\n', 1)
    s = re.sub(r'  stiffness_nominal: \[.*?\].*\n', '  stiffness_nominal: %s\n' % fmt(K), s)
    s = re.sub(r'  stiffness_provenance: \[.*?\]\n', '  stiffness_provenance: [E, E, E, E, E, E]\n', s)
    s = re.sub(r'  rotor_inertia_nominal: \[.*?\].*\n', '  rotor_inertia_nominal: %s\n' % fmt(Jr * rotor_scale), s)
    s = s.replace('  rotor_inertia_factor: [0.5, 2.0]', '  rotor_inertia_factor: [0.7, 1.4]')
    s = re.sub(r'  rotor_inertia_provenance: \[.*?\]\n', '  rotor_inertia_provenance: [C, C, C, C, C, C]\n', s)
    s = s.replace('  robots: 20\n', '  robots: 12\n')
    s = s.replace('    val_robots: 2', '    val_robots: 2')
    s = s.replace('  max_acceleration: 4.0', '  max_acceleration: 2.0')
    s = s.replace('    max_acceleration: [1.0, 8.0]', '    max_acceleration: [0.5, 3.0]')
    s = s.replace('  sample_time_step: 0.001        # 1 kHz FRI; also the control period T_c',
                  '  sample_time_step: 0.002        # 500 Hz, as the COMAU id_moddyn logs')
    s = re.sub(r'output: data/identification/.*\.parquet', 'output: data/identification/%s_ladder_%s.parquet' % (ROBOT, rung), s)
    s = s.replace('    coulomb_fraction: 0.02', '    coulomb_fraction: %.4f' % (coul_frac if motor_friction else 0.0))
    s = s.replace('    viscous_fraction: 0.05', '    viscous_fraction: %.3f' % (0.02 if motor_friction else 0.0))
    s = s.replace('      quantization: 5.989e-8     # rad per count, measured on the iiwa [S-1]',
                  '      quantization: %.1e       # rad per count (motor encoder through the gear, assumed)' % quant)
    if not noise:
        s = s.replace('  noise:\n    enabled: true', '  noise:\n    enabled: false')

    # Assemble per-rung plant_extras block (link friction, nonlinear spring, RV transmission error)
    pe = []
    if link_friction:
        pe.append("""    link_friction:
      tier: fixed
      viscous: {nominal: %s, factor: [0.5, 2.0]}
      coulomb: {nominal: %s, factor: [0.5, 2.0]}
      provenance: E
      integration: implicit""" % (fmt(0.002 * eff), fmt(0.5 * coul_link)))
    if 'spring' in extras:
        pe.append("""    stiffness_nonlinearity:
      factors: [0.6, 1.0, 1.1]
      breakpoints_effort_fraction: [0.1, 0.6]
      provenance: E""")
    if 'te' in extras:
        pe.append("""    transmission_error:
      amplitude: %.1e          # rad (RV reducer, ~10 arcsec at 5e-5)
      order: %.1f
      random_phase: true
      provenance: E""" % (te_amp, float(np.median(np.abs(J['gear_ratio'])))))
    s = block_remove(s, 'plant_extras', 2)
    s = s.replace('  rigid_time_step: auto', '  plant_extras:%s\n  rigid_time_step: auto' % (
        ('\n' + '\n'.join(pe)) if pe else ' {}'))
    desc = desc + ('; reflected rotor inertia x%g' % rotor_scale if rotor_scale != 1.0 else '')
    if DATASHEET and ROBOT == 'nj110':
        rung, desc = rung + 'd', desc + '; COMAU datasheet rotor inertia J_m K_r^2'
    hdr = ('# dynbench %s ladder (generated by scripts/nj110_make_config.py from config/sim_ladder/iiwa_R6.yaml and\n'
           '# assets/robots/%s); rung %s: %s\n# stiffness from link modes %s Hz at q0; motor Coulomb fraction'
           ' %.4f of the effort limit\n# controller pd_gravity (simulation.controller.allow_feedforward: gate 1 refuses the file, so'
           ' build with\n# elastic_robot_sim scripts/build_round6.py ... --refusal-ok)\n' % (LABEL.replace('COMAU ', ''), ASSET, rung, desc, fmt(f_mode), coul_frac))
    if DATASHEET and ROBOT == 'nj110':
        hdr += '# rotor inertia = COMAU datasheet J_m K_r^2 (URDF <transmission>: comau_motor_data.json, run-in gear ratios)\n'
    if ROBOT != 'nj110':
        hdr += ('# no motor data for this robot: rotor inertia = NJ110 datasheet J_m K_r^2 x M_jj/M_jj,NJ110 at q0,'
                ' friction = NJ110 fractions of the effort limit\n')
    path = os.path.join(ROOT, 'assets', 'robots', ASSET, 'ladder', '%s_%s.yaml' % (ROBOT, rung))   # private
    open(path, 'w').write(hdr + s)
    return path


RUNGS_M = (('M1', 'elastic, linear spring, motor friction, no extras, no noise', (), False, False),
           ('M3', '+ nonlinear spring + RV transmission error', ('spring', 'te'), False, False),
           ('M4', '+ link friction after the gear', ('spring', 'te'), True, False),
           ('M6', '+ noise', ('spring', 'te'), True, True),
           ('M4m', 'friction only on the motor side, noise', ('spring', 'te'), False, True))

if '--m' in sys.argv:
    for args in RUNGS_M:
        print(make(*args, rotor_scale=ROTOR_SCALE))
    print(make('M10', 'corrected: friction on the motor side, transmission error / 10, encoder quantum / 5, noise',
               ('spring', 'te'), False, True, rotor_scale=ROTOR_SCALE, te_amp=5.0e-6, quant=1.0e-8))
    sys.exit(0)

RUNGS_N = (('N1', 'elastic, linear spring, motor friction, no extras, no noise', (), False, False),
             ('N3', '+ nonlinear spring + RV transmission error', ('spring', 'te'), False, False),
             ('N4', '+ link friction after the gear', ('spring', 'te'), True, False),
             ('N6', '+ noise', ('spring', 'te'), True, True),
             ('N4m', 'friction only on the motor side, noise', ('spring', 'te'), False, True))
pick = [x for x in sys.argv[1:] if x in [r[0] for r in RUNGS_N]]
for args in RUNGS_N:
    if not pick or args[0] in pick:
        print(make(*args))
print('K', np.round(K, -2), 'Jr', np.round(Jr, 1), 'coulomb fraction', round(coul_frac, 4))
