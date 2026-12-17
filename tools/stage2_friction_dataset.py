"""Stage-2 identification test: the stage-1 rigid target plus the r9 plant's link-side friction.

    uv run python tools/stage2_friction_dataset.py --platform iiwa_drive --friction fixed
    uv run python tools/stage2_friction_dataset.py --platform ur10 --friction tier

Same rows, bags, split and inputs as the r9 production file (and as stage 1).  The target ``ft`` becomes
``RNEA_URDF(q, dq, ddq) + b * dq + c * tanh(dq / eps)``: the r9 plant's link friction law
(``elastic_sim.identification.FrictionModel``, ``eps`` = ``COULOMB_EPSILON`` = 1e-3, the plant's), evaluated on the
motor-side velocity, which is the link velocity in this test (no elasticity yet).  It is the sign the link side
sees: the transmission must supply the torque friction takes away.  Motor friction stays out, as in r9: it acts
before the transmission and the link-side target never sees it.

``--friction``:

* ``fixed``: one law for every bag, per joint the median over the r9 tiers of ``link_viscous__*`` /
  ``link_coulomb__*``.  A model with a right rigid part and a right friction law fits it to the noise: this tests
  whether the LNN separates rigid dynamics and friction at all.
* ``tier``: each bag keeps its own r9 tier's coefficients (log-uniform over a 27x range).  Test tiers are not in
  train, so no single law fits them: the script prints the oracle floor, the test RMSE of the best single law
  ``b * dq + c * tanh(dq / eps)`` fitted by least squares on the train rows of the noiseless friction.  That is
  what r9's friction alone costs a model with one friction law.

Files under ``data/identification/stage2_friction_<friction>/<platform>/``, each with a contract sidecar:

* ``<stem>_stage2_<friction>.parquet`` (train on this): target plus white noise at each bag's r9 ft sigma;
* ``<stem>_stage2_<friction>_clean.parquet`` (score on this): the exact target, same rows;
* ``<stem>_stage2_<friction>_parts.npz``: ``rigid`` and ``friction`` ``[rows, n]``, the two parts of the clean
  target, plus the coefficients, so a score can check how the model split them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
import pyarrow.parquet as pq

from stage1_rigid_dataset import PLATFORMS, SIM, derivative

# elastic_sim.identification.COULOMB_EPSILON: the smoothing the r9 plant's link friction is evaluated with
# (PlantExtras.epsilon default; dataset_worklist builds PlantExtras without overriding it).
LINK_EPSILON = 1.0e-3


def friction_torque(dq, viscous, coulomb):
    return viscous * dq + coulomb * np.tanh(dq / LINK_EPSILON)


def oracle_floor(dq, friction, train, test):
    """Test RMSE per joint (and pooled) of the best single law ``b dq + c tanh(dq/eps)``, least squares on train."""
    best = np.empty_like(friction[test])
    coeffs = []
    for j in range(dq.shape[1]):
        design = np.stack([dq[:, j], np.tanh(dq[:, j] / LINK_EPSILON)], axis=1)
        solution, *_ = np.linalg.lstsq(design[train], friction[train, j], rcond=None)
        best[:, j] = design[test] @ solution
        coeffs.append(solution)
    error = best - friction[test]
    return np.sqrt((error ** 2).mean(axis=0)), float(np.sqrt((error ** 2).mean())), np.array(coeffs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    parser.add_argument("--friction", choices=("fixed", "tier"), required=True)
    parser.add_argument("--seed", type=int, default=0, help="the noise's seed")
    args = parser.parse_args()
    source, urdf = (SIM / p for p in PLATFORMS[args.platform])
    contract = json.loads(source.with_suffix(".contract.json").read_text())
    n = int(contract["n_dof"])
    window, poly = int(contract["differentiation"]["sg_window"]), int(contract["differentiation"]["sg_poly"])

    names = pq.ParquetFile(source).schema_arrow.names
    joints = [name.split("__", 1)[1] for name in names if name.startswith("noise_sigma_ft__")]
    if len(joints) != n:
        raise ValueError(f"{source}: {len(joints)} noise_sigma_ft__ columns for {n} joints")
    sigma_cols = [f"noise_sigma_ft__{j}" for j in joints]
    viscous_cols = [f"link_viscous__{j}" for j in joints]
    coulomb_cols = [f"link_coulomb__{j}" for j in joints]
    columns = (["t", "bag", "experiment", "tier", "backend", "split"]
               + [f"{p}{j}" for p in ("q", "dq", "tau") for j in range(n)])
    frame = pq.read_table(source, columns=columns + sigma_cols + viscous_cols + coulomb_cols).to_pandas()
    sigma = frame[sigma_cols].to_numpy(np.float64)
    viscous = frame[viscous_cols].to_numpy(np.float64)
    coulomb = frame[coulomb_cols].to_numpy(np.float64)
    frame = frame.drop(columns=sigma_cols + viscous_cols + coulomb_cols)

    if args.friction == "fixed":
        per_tier = frame.assign(**{f"v{j}": viscous[:, j] for j in range(n)},
                                **{f"c{j}": coulomb[:, j] for j in range(n)}).groupby("tier").first()
        viscous_law = np.array([per_tier[f"v{j}"].median() for j in range(n)])
        coulomb_law = np.array([per_tier[f"c{j}"].median() for j in range(n)])
        viscous = np.broadcast_to(viscous_law, viscous.shape)
        coulomb = np.broadcast_to(coulomb_law, coulomb.shape)
        coefficients = {"viscous": viscous_law.tolist(), "coulomb": coulomb_law.tolist(),
                        "rule": "per joint, median over the r9 tiers of link_viscous__* / link_coulomb__*"}
    else:
        coefficients = {"rule": "each bag keeps its r9 tier's link_viscous__* / link_coulomb__*"}

    q = frame[[f"q{j}" for j in range(n)]].to_numpy(np.float32).astype(np.float64)
    dq = frame[[f"dq{j}" for j in range(n)]].to_numpy(np.float32).astype(np.float64)
    ddq = derivative(frame["t"].to_numpy(), dq.astype(np.float32), frame["bag"].to_numpy(), window, poly)
    ddq = ddq.astype(np.float32).astype(np.float64)

    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    if model.nq != n:
        raise ValueError(f"{urdf}: nq {model.nq} != the dataset's {n} joints")
    rigid = np.empty_like(q)
    for i in range(len(q)):
        rigid[i] = pin.rnea(model, data, q[i], dq[i], ddq[i])
    friction = friction_torque(dq, viscous, coulomb)
    tau = rigid + friction
    noise = np.random.default_rng(args.seed).standard_normal(tau.shape) * sigma

    tag = f"stage2_{args.friction}"
    out_dir = SIM / "data" / "identification" / f"stage2_friction_{args.friction}" / args.platform
    out_dir.mkdir(parents=True, exist_ok=True)
    law = "b dq + c tanh(dq / 1e-3) (the r9 plant's link friction, on the motor-side velocity)"
    which = ("one law for every bag (median r9 tier)" if args.friction == "fixed"
             else "each bag's own r9 tier coefficients")
    base = dict(contract)
    base.update({
        "target_semantics": f"URDF rigid inverse dynamics RNEA(q, dq, ddq) + link friction {law} [N·m]",
        "target_instrument": "simulator_ground_truth",
        "target_clean_column": None,
        "privileged": None, "privileged_columns": [], "audit_columns": [],
        "dataset_sha256": None,
    })
    stage = {"source": str(source.relative_to(SIM)), "urdf": str(urdf.relative_to(SIM)),
             "ddq": f"savgol window {window} order {poly} per bag, float32, as CustomDataset",
             "friction": args.friction, "friction_law": law, "epsilon": LINK_EPSILON, "coefficients": coefficients}
    for suffix, target, contains, source_kind in (
            (tag, tau + noise, f"nominal-URDF rigid dynamics + link friction ({which}) + white noise at each bag's "
                               "r9 ft sigma; no elasticity, gain/offset error or transmission error (stage-2 "
                               "identification test, train file)", "measured"),
            (f"{tag}_clean", tau, f"nominal-URDF rigid dynamics + link friction ({which}) only (stage-2 "
                                  "identification test, scoring file)", "clean")):
        for j in range(n):
            frame[f"ft{j}"] = target[:, j].astype(np.float32)
        out = out_dir / f"{source.stem}_{suffix}.parquet"
        frame.to_parquet(out, index=False)
        sidecar = dict(base)
        sidecar.update({"target_contains": contains, "target_source": source_kind,
                        "stage2_friction": dict(stage, noise="white, per-bag r9 noise_sigma_ft"
                                                if source_kind == "measured" else None,
                                                seed=args.seed if source_kind == "measured" else None)})
        out.with_suffix(".contract.json").write_text(json.dumps(sidecar, indent=1))
        print(f"{out}: {len(frame)} rows")
    np.savez_compressed(out_dir / f"{source.stem}_{tag}_parts.npz", rigid=rigid, friction=friction,
                        viscous=np.asarray(viscous), coulomb=np.asarray(coulomb),
                        split=frame["split"].to_numpy().astype(str))

    split = frame["split"].to_numpy()
    train, test = split == "train", split == "test"
    rms = lambda x: np.sqrt((x ** 2).mean(axis=0))  # noqa: E731
    print(f"test RMS per joint: rigid {np.round(rms(rigid[test]), 3).tolist()}")
    print(f"                    friction {np.round(rms(friction[test]), 3).tolist()}")
    print(f"test noise floor per joint {np.round(rms(noise[test]), 4).tolist()}, "
          f"pooled {np.sqrt((noise[test] ** 2).mean()):.4f}")
    per_joint, pooled, fitted = oracle_floor(dq, friction, train, test)
    print(f"oracle single-law friction floor on test: per joint {np.round(per_joint, 4).tolist()}, pooled "
          f"{pooled:.4f} (fitted b, c per joint {np.round(fitted, 3).tolist()})")


if __name__ == "__main__":
    main()
