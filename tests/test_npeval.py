"""``elastic_sim.npeval``: the torch-free readers agree with pyarrow and torch, and ``data.load`` follows the contract."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
minipq = pytest.importorskip("elastic_sim.npeval.minipq", reason="needs libsnappy.so.1 and libzstd.so.1")
from elastic_sim.npeval import data, evalcore, ptload  # noqa: E402


def _frame(n_dof=2, bags=3, rows=40, dt=0.01):
    rng = np.random.default_rng(0)
    parts = []
    for b in range(bags):
        t = np.arange(rows) * dt
        cols = {"t": t, "bag": np.full(rows, b, np.int64),
                "split": np.where(b == bags - 1, "test", "train"), "backend": "mujoco"}
        for j in range(n_dof):
            cols[f"q{j}"] = np.sin(t * (j + 1) + b).astype(np.float32)
            cols[f"dq{j}"] = ((j + 1) * np.cos(t * (j + 1) + b)).astype(np.float32)
            cols[f"ft{j}"] = rng.normal(size=rows)
        parts.append(pd.DataFrame(cols))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("codec", ["snappy", "zstd", "gzip", "none"])
@pytest.mark.parametrize("dictionary", [True, False])
def test_minipq_matches_pyarrow(tmp_path, codec, dictionary):
    df = _frame()
    path = tmp_path / "f.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression=codec,
                   use_dictionary=dictionary)
    got = minipq.read_parquet(path)
    ref = pq.read_table(path).to_pandas()
    assert list(got.columns) == list(ref.columns)
    for c in ref.columns:
        np.testing.assert_array_equal(np.asarray(got[c]), np.asarray(ref[c]), err_msg=c)


def test_ptload_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    sd = {"w": torch.randn(3, 4), "b": torch.randn(4, dtype=torch.float64), "i": torch.arange(5),
          "flag": torch.tensor([True, False]), "view": torch.randn(6, 6)[1:4, ::2]}
    blob = {"model_state_dict": sd, "model": {"class_path": "lnn_tau_res.X", "kwargs": {"h": 8}},
            "best_val_rmse": 0.5}
    path = tmp_path / "c.pt"
    torch.save(blob, path)
    got = ptload.load(path)
    assert got["model"] == blob["model"] and got["best_val_rmse"] == 0.5
    for k, v in sd.items():
        np.testing.assert_array_equal(got["model_state_dict"][k], v.numpy(), err_msg=k)


def test_data_load_follows_contract(tmp_path):
    df = _frame()
    path = tmp_path / "d.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
    path.with_suffix(".contract.json").write_text(json.dumps({"n_dof": 2,
                                                              "differentiation": {"sg_window": 7, "sg_poly": 3}}))
    d = data.load(path, backend="mujoco")
    assert d["n"] == 2 and d["q"].shape == (120, 2) and set(d["bag_index"]) == {0, 1, 2}
    assert (d["split"] == "test").sum() == 40
    # Savitzky-Golay derivative of dq = (j+1) cos((j+1) t + b): -(j+1)^2 sin(...) away from the bag edges
    t, b = d["t"], d["bag"]
    exact = np.column_stack([-(j + 1) ** 2 * np.sin(t * (j + 1) + b) for j in range(2)])
    inner = np.concatenate([idx[5:-5] for idx in d["bag_index"].values()])
    np.testing.assert_allclose(d["ddq"][inner], exact[inner], atol=2e-3)


def test_evalcore_masks_the_burn_in():
    class Zero:
        def predict_bag(self, q, dq, ddq):
            z = np.zeros_like(q)
            return {"tau": z + 1, "tau_rig": z, "res": z}

    t = np.tile(np.arange(10) * 0.1, 2)
    d = {"q": np.zeros((20, 2)), "dq": np.zeros((20, 2)), "ddq": np.zeros((20, 2)), "t": t,
         "bag_index": {0: np.arange(10), 1: np.arange(10, 20)}}
    out = evalcore.run(Zero(), d, exclude_head_s=0.25)
    assert (out["pred"] == 1).all() and out["keep"].sum() == 14
