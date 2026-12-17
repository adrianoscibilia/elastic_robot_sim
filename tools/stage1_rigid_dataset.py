"""Stage-1 identification test: the r9 trajectories with the target replaced by the URDF's rigid inverse dynamics.

    uv run python tools/stage1_rigid_dataset.py --platform iiwa_drive
    uv run python tools/stage1_rigid_dataset.py --platform ur10

Same rows, bags, split and inputs (``q``, ``dq``, ``tau``) as the r9 production file; the target ``ft`` becomes
``RNEA_URDF(q, dq, ddq)`` (pinocchio), with ``ddq`` the derivative the consumer computes itself
(``dynamic_model_nn`` ``CustomDataset``: Savitzky-Golay per bag, the contract's window and order).  No friction,
elasticity, noise or transmission error: a model whose rigid part is right fits it to round-off, so any error left
is the network's or the training's, not the data's.

Two files under ``data/identification/stage1_rigid/<platform>/``, each with a contract sidecar that says so:

* ``<stem>_stage1_rigid.parquet`` (train on this): the target plus white Gaussian noise at each bag's r9 torque-sensor
  sigma (``noise_sigma_ft__<joint>``; no gain or offset error).  It keeps r9's per-joint loss weights
  (``1 / std``): without it the wrist's near-zero torque (std ~1e-3 N·m) would weigh ~1000x the main joints.
  The noise is the irreducible floor of the training loss, known exactly.
* ``<stem>_stage1_rigid_clean.parquet`` (score on this): the exact target, same rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
import pyarrow.parquet as pq
from scipy.signal import savgol_filter

SIM = Path(__file__).resolve().parents[1]
PLATFORMS = {
    "iiwa_drive": ("data/identification/r9/iiwa_drive/kuka_lbr_iiwa_14_r820_table_drive_round9.parquet",
                   "assets/robots/kuka_lbr_iiwa_14_r820_table/description/kuka_lbr_iiwa_14_r820_table.urdf"),
    "ur10": ("data/identification/r9/ur10/ur10_table_round9.parquet",
             "assets/robots/ur10_table/description/ur10_table.urdf"),
}


def derivative(time, dq, bags, window, poly):
    """``CustomDataset._differentiate_by_trajectory``: per bag (file order), SG if evenly spaced, else gradient."""
    out = np.zeros_like(dq)
    for bag in pd.unique(bags):
        idx = np.flatnonzero(bags == bag)
        t, v = time[idx], dq[idx]
        w = min(window, len(idx) if len(idx) % 2 else len(idx) - 1)
        step = np.diff(t)
        if w >= 3 and poly < w and np.allclose(step, step[0], rtol=1e-4, atol=1e-9):
            out[idx] = savgol_filter(v, w, poly, deriv=1, delta=step[0], axis=0, mode="interp")
        else:
            out[idx] = np.gradient(v, t, axis=0, edge_order=1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    parser.add_argument("--seed", type=int, default=0, help="the noise's seed")
    args = parser.parse_args()
    source, urdf = (SIM / p for p in PLATFORMS[args.platform])
    contract = json.loads(source.with_suffix(".contract.json").read_text())
    n = int(contract["n_dof"])
    window, poly = int(contract["differentiation"]["sg_window"]), int(contract["differentiation"]["sg_poly"])

    columns = (["t", "bag", "experiment", "tier", "backend", "split"]
               + [f"{p}{j}" for p in ("q", "dq", "tau") for j in range(n)])
    joints = [name.split("__", 1)[1] for name in pq.ParquetFile(source).schema_arrow.names
              if name.startswith("noise_sigma_ft__")]
    if len(joints) != n:
        raise ValueError(f"{source}: {len(joints)} noise_sigma_ft__ columns for {n} joints")
    frame = pq.read_table(source, columns=columns + [f"noise_sigma_ft__{j}" for j in joints]).to_pandas()
    sigma = frame[[f"noise_sigma_ft__{j}" for j in joints]].to_numpy(np.float64)
    frame = frame.drop(columns=[f"noise_sigma_ft__{j}" for j in joints])
    q = frame[[f"q{j}" for j in range(n)]].to_numpy(np.float32).astype(np.float64)
    dq = frame[[f"dq{j}" for j in range(n)]].to_numpy(np.float32).astype(np.float64)
    # The consumer casts to float32 before differentiating: do the same, so the target matches its ddq.
    ddq = derivative(frame["t"].to_numpy(), dq.astype(np.float32), frame["bag"].to_numpy(), window, poly)
    ddq = ddq.astype(np.float32).astype(np.float64)

    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    if model.nq != n:
        raise ValueError(f"{urdf}: nq {model.nq} != the dataset's {n} joints")
    tau = np.empty_like(q)
    for i in range(len(q)):
        tau[i] = pin.rnea(model, data, q[i], dq[i], ddq[i])
    noise = np.random.default_rng(args.seed).standard_normal(tau.shape) * sigma

    out_dir = SIM / "data" / "identification" / "stage1_rigid" / args.platform
    out_dir.mkdir(parents=True, exist_ok=True)
    base = dict(contract)
    base.update({
        "target_semantics": "URDF rigid inverse dynamics RNEA(q, dq, ddq) on the motor-side inputs [N·m]",
        "target_instrument": "simulator_ground_truth",
        "target_clean_column": None,
        "privileged": None, "privileged_columns": [], "audit_columns": [],
        "dataset_sha256": None,
    })
    test = (frame["split"] == "test").to_numpy()
    for suffix, target, contains, source_kind in (
            ("stage1_rigid", tau + noise,
             "rigid-body dynamics of the nominal URDF plus white noise at each bag's r9 ft sigma; no friction, "
             "elasticity, gain/offset error or transmission error (stage-1 identification test, train file)",
             "measured"),
            ("stage1_rigid_clean", tau,
             "rigid-body dynamics of the nominal URDF only (stage-1 identification test, scoring file)", "clean")):
        for j in range(n):
            frame[f"ft{j}"] = target[:, j].astype(np.float32)
        out = out_dir / f"{source.stem}_{suffix}.parquet"
        frame.to_parquet(out, index=False)
        contract = dict(base)
        contract.update({"target_contains": contains, "target_source": source_kind,
                         "stage1_rigid": {"source": str(source.relative_to(SIM)), "urdf": str(urdf.relative_to(SIM)),
                                          "ddq": f"savgol window {window} order {poly} per bag, float32, as "
                                                 "CustomDataset",
                                          "noise": "white, per-bag r9 noise_sigma_ft" if source_kind == "measured"
                                          else None, "seed": args.seed if source_kind == "measured" else None}})
        out.with_suffix(".contract.json").write_text(json.dumps(contract, indent=1))
        print(f"{out}: {len(frame)} rows")
    rms = np.sqrt((tau[test] ** 2).mean(axis=0))
    floor = np.sqrt((noise[test] ** 2).mean(axis=0))
    print(f"test target RMS per joint {np.round(rms, 3).tolist()}")
    print(f"test noise floor per joint {np.round(floor, 4).tolist()}, pooled {np.sqrt((noise[test] ** 2).mean()):.4f}")


if __name__ == "__main__":
    main()
