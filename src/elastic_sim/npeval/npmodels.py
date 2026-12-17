"""Torch-free (numpy, float64) inference of the four final tau-free model classes.

Mirrors dynamic_model_nn: lnn_tau_res / kalnn_tau_res (rigid Lagrangian + r(q, dq)),
lnn_twomass / kalnn_twomass (same, filtered by the two-mass transmission filter,
sequence_models.TwoMassMixin + twomass_filter._sequential).  The Euler-Lagrange
torque uses central finite differences of M(q) and V(q) in float64 instead of
torch.func's jacrev; everything else is the same arithmetic.
"""
from __future__ import annotations

import numpy as np

from . import ptload


def softplus(x):
    return np.logaddexp(0.0, x)


def silu(x):
    return x / (1.0 + np.exp(-x))


class MLP:
    def __init__(self, sd, prefix, act, out_act=None):
        self.W = [sd[f"{prefix}.net.{i}.weight"].astype(np.float64) for i in (0, 2, 4)]
        self.b = [sd[f"{prefix}.net.{i}.bias"].astype(np.float64) for i in (0, 2, 4)]
        self.act, self.out_act = act, out_act

    def __call__(self, x):
        h = self.act(x @ self.W[0].T + self.b[0])
        h = self.act(h @ self.W[1].T + self.b[1])
        y = h @ self.W[2].T + self.b[2]
        return self.out_act(y) if self.out_act else y


class KANLinear:
    def __init__(self, sd, prefix, spline_order):
        self.base = sd[f"{prefix}.base_weight"].astype(np.float64)          # [out, in]
        spline = sd[f"{prefix}.spline_weight"].astype(np.float64)           # [out, in, c]
        scaler = sd.get(f"{prefix}.spline_scaler")
        if scaler is not None:
            spline = spline * scaler.astype(np.float64)[..., None]
        self.spline = spline.reshape(spline.shape[0], -1)                    # [out, in*c]
        self.grid = sd[f"{prefix}.grid"].astype(np.float64)                  # [in, G+2k+1]
        self.k = spline_order

    def bases(self, x):
        g = self.grid[None]                                                  # [1, in, m]
        x = x[..., None]
        b = ((x >= g[:, :, :-1]) & (x < g[:, :, 1:])).astype(np.float64)
        for k in range(1, self.k + 1):
            b = ((x - g[:, :, :-(k + 1)]) / (g[:, :, k:-1] - g[:, :, :-(k + 1)]) * b[:, :, :-1]
                 + (g[:, :, k + 1:] - x) / (g[:, :, k + 1:] - g[:, :, 1:-k]) * b[:, :, 1:])
        return b                                                             # [N, in, c]

    def __call__(self, x):
        return silu(x) @ self.base.T + self.bases(x).reshape(len(x), -1) @ self.spline.T


class KAN:
    def __init__(self, sd, prefix, spline_order):
        idx = sorted({int(k.split(".")[3]) for k in sd if k.startswith(prefix + ".net.layers.")})
        self.layers = [KANLinear(sd, f"{prefix}.net.layers.{i}", spline_order) for i in idx]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class FinalModel:
    """One checkpoint of lnn_tau_res / kalnn_tau_res / lnn_twomass / kalnn_twomass."""

    def __init__(self, path, time_step=None):
        blob = ptload.load(path)
        self.path = str(path)
        self.record = blob["model"]
        self.class_path = self.record["class_path"]
        self.kwargs = dict(self.record["kwargs"])
        self.normalization = blob["normalization"]
        self.best_val_rmse = blob.get("best_val_rmse")
        sd = blob["model_state_dict"]
        self.kan = self.class_path.startswith("kalnn")
        self.twomass = "twomass" in self.class_path
        self.n = int(sd["mass_eye"].shape[0])
        if self.kan:
            k = int(self.kwargs.get("kan_spline_order", 3))
            self.M_net, self.V_net, self.res_net = (KAN(sd, p, k) for p in ("M_net", "V_net", "res_net"))
        else:
            self.M_net = MLP(sd, "M_net", softplus)
            self.V_net = MLP(sd, "V_net", np.tanh)
            self.res_net = MLP(sd, "res_net", np.tanh)
        self.rows, self.cols = sd["tril_rows"], sd["tril_cols"]
        # dynamic_model_nn lnn_tau_res.cholesky_entries: an MLP checkpoint with mass_factor_signed = True puts the
        # softplus on L's diagonal only; one without the key (written before it) on every entry.  KAN: no softplus.
        self.mass_factor = None if self.kan else ("signed" if bool(sd.get("mass_factor_signed", False)) else "legacy")
        if self.twomass:
            lo, hi = sd["stiffness_low"].astype(float), sd["stiffness_high"].astype(float)
            self.K = lo + (hi - lo) / (1 + np.exp(-sd["stiffness_logit"].astype(float)))
            zl, zh = sd["zeta_low"].astype(float), sd["zeta_high"].astype(float)
            self.zeta = zl + (zh - zl) / (1 + np.exp(-sd["zeta_logit"].astype(float)))
            self.coupling = self.kwargs.get("coupling", "diagonal")
            self.integrator = self.kwargs.get("integrator", "trapezoidal")
            self.time_step = float(time_step if time_step is not None else self.kwargs["time_step"])
        if self.normalization.get("normalize_target"):
            raise NotImplementedError("normalized-target checkpoints not handled")

    # -- rigid Lagrangian part ---------------------------------------------
    def mass(self, q):
        Lf = self.M_net(q)
        if self.mass_factor == "legacy":
            Lf = softplus(Lf)
        elif self.mass_factor == "signed":
            Lf = np.where(self.rows == self.cols, softplus(Lf), Lf)
        L = np.zeros((len(q), self.n, self.n))
        L[:, self.rows, self.cols] = Lf
        return L @ L.transpose(0, 2, 1) + 1e-3 * np.eye(self.n)

    def potential(self, q):
        return self.V_net(q)[:, 0]

    def rigid(self, q, dq, ddq, h=1e-5, chunk=20000):
        taus, Ms = [], []
        for s in range(0, len(q), chunk):
            qc, dqc, ddqc = q[s:s + chunk], dq[s:s + chunk], ddq[s:s + chunk]
            N, n = qc.shape
            M = self.mass(qc)
            dM = np.empty((N, n, n, n))            # dM[:, k] = dM/dq_k
            dV = np.empty((N, n))
            for k in range(n):
                e = np.zeros(n); e[k] = h
                dM[:, k] = (self.mass(qc + e) - self.mass(qc - e)) / (2 * h)
                dV[:, k] = (self.potential(qc + e) - self.potential(qc - e)) / (2 * h)
            # H_cross dq = sum_k (dM/dq_k dq) dq_k ; dL/dq_k = 0.5 dq^T dM_k dq - dV_k
            dMdq = np.einsum("nkij,nj->nki", dM, dqc)              # [N, k, i] = (dM_k dq)_i
            Mdot_dq = np.einsum("nki,nk->ni", dMdq, dqc)
            dLdq = 0.5 * np.einsum("nki,ni->nk", dMdq, dqc) - dV
            tau = np.einsum("nij,nj->ni", M, ddqc) + Mdot_dq - dLdq
            taus.append(tau); Ms.append(M)
        return np.concatenate(taus), np.concatenate(Ms)

    def residual(self, q, dq):
        return self.res_net(np.concatenate([q, dq], axis=1))

    # -- prediction over one bag ---------------------------------------------
    def predict_bag(self, q, dq, ddq):
        """Return dict with tau (prediction), tau_rig, res, and for two-mass delta, tau_r."""
        tau_rig, M = self.rigid(q, dq, ddq)
        res = self.residual(q, dq)
        out = {"tau_rig": tau_rig, "res": res}
        if not self.twomass:
            out["tau"] = tau_rig + res
            return out
        tau_r = tau_rig + res
        Mbar = np.diagonal(M, axis1=1, axis2=2).mean(axis=0)
        D = 2.0 * self.zeta * np.sqrt(self.K * Mbar)
        tau_s, delta, vel = two_mass_sequential(tau_r, M, self.K, D, self.time_step, self.coupling, self.integrator)
        out.update(tau=tau_s, tau_r=tau_r, delta=delta, delta_dot=vel, D=D, M_bar=Mbar)
        return out


def two_mass_sequential(tau_r, M, K, D, h, coupling="full", integrator="trapezoidal"):
    """twomass_filter._sequential for one bag: tau_r [T, n], M [T, n, n]."""
    T, n = tau_r.shape
    full = coupling == "full"
    m = M if full else np.diagonal(M, axis1=1, axis2=2)
    delta = np.empty((T, n)); vel = np.empty((T, n))
    delta[0] = tau_r[0] / K; vel[0] = 0.0
    acc = np.zeros(n)
    if integrator != "trapezoidal":
        raise NotImplementedError
    lift = np.diag(0.5 * h * D + 0.25 * h * h * K)
    for k in range(T - 1):
        pv = vel[k] + 0.5 * h * acc
        pd = delta[k] + h * vel[k] + 0.25 * h * h * acc
        rhs = tau_r[k + 1] - D * pv - K * pd
        if full:
            acc = np.linalg.solve(m[k + 1] + lift, rhs)
        else:
            acc = rhs / (m[k + 1] + np.diag(lift))
        vel[k + 1] = pv + 0.5 * h * acc
        delta[k + 1] = pd + 0.25 * h * h * acc
    return K * delta + D * vel, delta, vel
