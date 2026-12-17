"""CustomDataset-equivalent loading (dynamic_model_nn/dataset.py) in numpy."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from . import minipq


def load(path, split=None, backend=None):
    path = Path(path)
    df = minipq.read_parquet(path)
    contract = json.loads(path.with_suffix(".contract.json").read_text())
    if backend is not None and "backend" in df.columns:
        df = df[df["backend"] == backend].reset_index(drop=True)
    n = int(contract["n_dof"])
    diff = contract.get("differentiation") or {}
    w, p = int(diff.get("sg_window") or 11), int(diff.get("sg_poly") or 3)
    f32 = lambda pre: np.column_stack([df[f"{pre}{i}"].to_numpy(np.float32) for i in range(n)])
    q, dq, ft = f32("q"), f32("dq"), f32("ft")
    t = df["t"].to_numpy(float)
    bags = df["bag"].to_numpy()
    order = {}
    for i, b in enumerate(bags):
        order.setdefault(b, []).append(i)
    ddq = np.zeros_like(dq)
    for b, idx in order.items():
        idx = np.asarray(idx)
        step = np.diff(t[idx])
        L = len(idx); win = min(w, L if L % 2 else L - 1)
        if win >= 3 and p < win and np.allclose(step, step[0], rtol=1e-4, atol=1e-9):
            ddq[idx] = savgol_filter(dq[idx], win, p, deriv=1, delta=step[0], axis=0, mode="interp")
        else:
            ddq[idx] = np.gradient(dq[idx], t[idx], axis=0, edge_order=1)
    splits = df["split"].to_numpy() if "split" in df.columns else None
    out = dict(q=q.astype(np.float64), dq=dq.astype(np.float64), ddq=ddq.astype(np.float32).astype(np.float64),
               ft=ft.astype(np.float64), t=t, bag=bags, split=splits, contract=contract, n=n,
               bag_index={b: np.asarray(i) for b, i in order.items()}, df=df)
    return out
