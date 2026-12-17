"""Roll a :mod:`npmodels` model over every bag of a :func:`data.load` dataset."""
import numpy as np


def run(model, d, exclude_head_s=0.0, keep_outputs=False):
    """Roll the model over every bag; return prediction arrays aligned to d rows and kept mask."""
    N, n = d["q"].shape
    pred = np.zeros((N, n)); rig = np.zeros((N, n)); res = np.zeros((N, n))
    delta = np.full((N, n), np.nan); taur = np.full((N, n), np.nan)
    keep = np.zeros(N, bool)
    for b, idx in d["bag_index"].items():
        o = model.predict_bag(d["q"][idx], d["dq"][idx], d["ddq"][idx])
        pred[idx] = o["tau"]; rig[idx] = o["tau_rig"]; res[idx] = o["res"]
        if "delta" in o:
            delta[idx] = o["delta"]; taur[idx] = o["tau_r"]
        t = d["t"][idx]
        keep[idx] = (t - t[0]) >= exclude_head_s
    return dict(pred=pred, rig=rig, res=res, delta=delta, tau_r=taur, keep=keep)


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))
