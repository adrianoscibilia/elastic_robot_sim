# Simulated plant ladders (`config/sim_ladder/`)

Schema-3 dataset configs for the plant ladders that `plan4ari-dynid-bench` benchmarks: each rung adds or changes
one plant effect, so a model's error can be attributed to it. Every file is an ordinary config for
`scripts/build_round6.py`; the benchmark only reads the Parquet files they produce.

They were written in `plan4ari-dynid-bench` (`configs/sim_ladder/`, A. Scibilia, CNR-STIIMA) and moved here
unchanged on 2026-12-17, so that this repository holds everything that generates data. Only the iiwa rungs are in
this folder: the COMAU ones are in the private assets submodule (below). The results, and the reading
of each rung, stay in `plan4ari-dynid-bench` (`METHODS.md`, `README.md`, the site).

## Build

```bash
.venv/bin/python scripts/build_round6.py --config config/sim_ladder/iiwa_R8a.yaml \
  --variants production --taufree --out-dir <out>
```

Add `--refusal-ok` for every rung with `simulation.controller.allow_feedforward: true` (`iiwa_R7`, all `nj110_*`
and `n220_*`): gate 1 refuses a feedforward controller and the output is written as `<stem>.refused.parquet`.
Always pass `--out-dir`: `dataset.output` is not unique across rungs (`nj110_N6d.yaml` writes
`nj110_ladder_N6.parquet`, the same name as `nj110_N6.yaml`).

The assets (`comau_nj110`, `comau_n220`, `kuka_lbr_iiwa_14_r820_table_heavy` included) come from the
`assets/robots` submodule; no `ELASTIC_SIM_ASSET_DIRS` is needed.

**The COMAU rungs are not in this folder.** Their numbers (stiffness from the identified NJ110 mass matrix, COMAU
datasheet rotor inertia, friction fractions; the N-220 ones are scaled from the NJ110) derive from COMAU data, which
are internal to the Plan4ARI consortium, and this repository is public. They are in the private assets repository,
next to the asset they derive from: `assets/robots/comau_nj110/ladder/nj110_*.yaml` and
`assets/robots/comau_n220/ladder/n220_*.yaml`. Build them the same way:

```bash
.venv/bin/python scripts/build_round6.py --config assets/robots/comau_nj110/ladder/nj110_N6d.yaml \
  --variants production --taufree --refusal-ok --out-dir <out>
```

## Rungs

**KUKA iiwa 14 (`iiwa_R*.yaml`)**: same seed, 20 robots and held-out test robots as round 7
(`config/identification/kuka_lbr_iiwa_14_r820_table_drive_round7_nopayload.yaml`), one effect per rung:

| Rung | Plant |
| --- | --- |
| R1 | elastic, linear spring, no extras, no motor friction, no noise |
| R2 / R3 / R4 / R5 | + nonlinear spring / + transmission error / + link friction / + motor friction |
| R6 | full round-7 plant + noise (reference rung) |
| R5m | friction only on the motor side, noise |
| R7 | R6 with gravity feedforward (`pd_gravity`) |
| R8a / R8b | R6 + gear backlash 1 / 3 arcmin (`plant_extras.backlash`) |
| R9 | R6 with LuGre link friction (`link_friction.law: lugre`) |
| R10n | "corrected" plant: motor-side friction, transmission error / 10, less noise |
| R10 | R10n on links 20 % heavier than the nominal URDF (`kuka_lbr_iiwa_14_r820_table_heavy`) |

**COMAU NJ110 (`assets/robots/comau_nj110/ladder/nj110_*.yaml`)**, 500 Hz, `pd_gravity`:

| Rungs | Plant |
| --- | --- |
| N1, N3, N4, N6, N4m | elastic -> + nonlinear spring and RV transmission error -> + link friction -> + noise; N4m motor-side friction only |
| N1d, N4d, N6d | N1/N4/N6 with the COMAU datasheet rotor inertia `J_m K_r^2` |
| N6r | N6 with the reflected rotor inertia x5 |
| N7, N7a-d, N7r | N6 with a computed-torque controller (`nominal_ct`) at several bandwidths; N7r with rotor x5 |
| M1, M3, M4, M6, M4m, M10 | the N-ladder with the reflected rotor inertia x5; M10 "corrected" (TE / 10, encoder quantum / 5) |

**COMAU N-220-2.7 (`assets/robots/comau_n220/ladder/n220_N1/N4/N6.yaml`)**: the NJ110 recipe on the SimReady asset, rotor inertia and friction scaled
from the NJ110.

## Generator

`scripts/nj110_make_config.py` writes the NJ110 and N-220 files into `assets/robots/<asset>/ladder/` (then commit
them in the submodule, see `assets/robots/README.md`), from `iiwa_R6.yaml` and the assets (usage in its docstring). On the current assets it reproduces `n220_N1/N4/N6` and `nj110_N1d/N4d/N6d` exactly. The other NJ110
rungs were generated from an earlier NJ110 asset (2026-12-01) or derived by hand (`N6r`, `N7*`); do not regenerate
them over the committed files.
