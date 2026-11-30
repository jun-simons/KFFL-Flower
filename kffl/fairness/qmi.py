"""Petz / sandwiched Renyi mutual information, categorical S (extension; notes/qft_renyi.tex).

Not in the paper.  With unit-norm score features z(r), group states and mixture

    M_s = (1/n_s) sum_{i: s_i = s} z_i z_i^T,   p_s = n_s / n,   M = sum_s p_s M_s   (tr = 1)

the global penalty (per label y with weights w_y if qmi-conditioning = "label") is

  "petz"        I = 1/(a-1) log2 sum_s p_s tr(M_s^a M^(1-a))                        (eq. cqp)
  "sandwiched"  I = 1/(a-1) log2 sum_s p_s tr[(M^b M_s M^b)^a],  b = (1-a)/(2a)     (eq. cqs)
  "petz-min"    inf over tau_R of the Petz divergence to rho_S (x) tau_R, in closed form
                I = a/(a-1) log2 tr[(sum_s p_s M_s^a)^(1/a)]      (not in the note's baseline;
                checked numerically in experiments/qft_renyi/probe_exact.py; no power of M^-1)
  "mmd"         ||m_0 - m_1||^2, m_s = mean of z: control, the one-hot KHSIC over 2 p_0^2 p_1^2

a = 1 gives the Holevo quantity for every entropy kind.  All are >= 0 with natural p_s (no
balancing).  Assumptions beyond the note:
  - random or grid features instead of the exact Gram matrix, on which "petz" at a = 2 is
    log2 K for ANY data with distinct scores (strictly PD kernel);
  - qmi-depolarize = e replaces M_s by (1-e) M_s + e I/D, a channel, so I stays >= 0;
  - powers act on eigenvalues above TOL * max (the rank threshold the note asks to report).

qmi-features = "rff": paired random features (rfm-dim, resampled as rfm-resample).
"grid": frequencies j h, j = 0..J, Gaussian weights (D = 2J + 1).  M_s is then a function of
E[cos(l h r)], E[sin(l h r)], l <= 2J, so FAIR1 sends O(K J) numbers instead of O(K D^2).  The
kernel is periodic with period 2 pi / h, which must exceed the score range.

FAIR1 sends additive statistics T (float64); FAIR2 broadcasts B = dI/dT at the global T and each
client returns the gradient of the local surrogate <B, T_k(w)>; these sum to grad I exactly.
"""

from __future__ import annotations

import math

import torch

from kffl.fairness.rmi import features, label_weights, strata

TOL = 1e-13
LN2 = math.log(2.0)


class _MatPow(torch.autograd.Function):
    """Symmetric ``C^t`` on the support; Daleckii-Krein backward, so repeated eigenvalues are fine."""

    @staticmethod
    def forward(ctx, C, t):
        ev, U = torch.linalg.eigh(C)
        keep = ev > TOL * ev.amax(-1, keepdim=True)
        f = torch.where(keep, ev.clamp(min=1e-300) ** t, torch.zeros_like(ev))
        ctx.save_for_backward(ev, U, keep, f)
        ctx.t = t
        return (U * f[..., None, :]) @ U.mT

    @staticmethod
    def backward(ctx, G):
        ev, U, keep, f = ctx.saved_tensors
        x, y = ev[..., :, None], ev[..., None, :]
        close = (x - y).abs() <= 1e-7 * (x.abs() + y.abs())
        deriv = ctx.t * ((x + y) / 2).clamp(min=1e-300) ** (ctx.t - 1)
        L = torch.where(close, deriv, (f[..., :, None] - f[..., None, :]) / torch.where(close, torch.ones_like(x - y), x - y))
        L = torch.where(keep[..., :, None] & keep[..., None, :], L, torch.zeros_like(L))
        return U @ (L * (U.mT @ ((G + G.mT) / 2) @ U)) @ U.mT, None


def mpow(C: torch.Tensor, t: float) -> torch.Tensor:
    return _MatPow.apply((C + C.mT) / 2, float(t))


def power_trace(C: torch.Tensor, t: float) -> torch.Tensor:
    """``tr C^t`` on the support."""
    ev = torch.linalg.eigvalsh((C + C.mT) / 2)
    keep = ev > TOL * ev.detach().amax(-1, keepdim=True)
    return torch.where(keep, torch.where(keep, ev, torch.ones_like(ev)) ** t, torch.zeros_like(ev)).sum(-1)


def _entropy(C: torch.Tensor) -> torch.Tensor:
    ev = torch.linalg.eigvalsh((C + C.mT) / 2)
    ev = torch.where(ev > TOL * ev.detach().amax(-1, keepdim=True), ev, torch.ones_like(ev))
    return -(ev * torch.log2(ev)).sum(-1)


def _trace(A: torch.Tensor) -> torch.Tensor:
    return torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)


def information(Ms: torch.Tensor, p: torch.Tensor, alpha: float, kind: str) -> torch.Tensor:
    """Global mutual information of the states ``Ms`` (K, D, D) with shares ``p`` (K,), in bits."""
    M = (p[:, None, None] * Ms).sum(0)
    if alpha == 1.0:  # Holevo quantity, the common limit
        return _entropy(M) - (p * _entropy(Ms)).sum()
    if kind == "petz":  # eq. (cqp)
        q = (p * _trace(mpow(Ms, alpha) @ mpow(M, 1.0 - alpha))).sum()
        return torch.log2(q) / (alpha - 1.0)
    if kind == "sandwiched":  # eq. (cqs)
        B = mpow(M, (1.0 - alpha) / (2.0 * alpha))
        X = B @ Ms @ B
        t = (X * X).sum((-2, -1)) if alpha == 2.0 else power_trace(X, alpha)
        return torch.log2((p * t).sum()) / (alpha - 1.0)
    if kind == "petz-min":
        A = (p[:, None, None] * (Ms @ Ms if alpha == 2.0 else mpow(Ms, alpha))).sum(0)
        return alpha / (alpha - 1.0) * torch.log2(power_trace(A, 1.0 / alpha))
    raise ValueError(f"unknown qmi kind {kind!r}")


# --------------------------------------------------------------------------
# Features and additive statistics
# --------------------------------------------------------------------------


def grid_weights(J: int, h: float, gamma: float, dtype=torch.float64) -> torch.Tensor:
    """``sqrt`` weights of the J + 1 frequencies; squares sum to 1, so ||z(r)|| = 1 exactly."""
    j = torch.arange(J + 1, dtype=dtype)
    w = torch.exp(-((j * h) ** 2) / (4.0 * gamma)) * torch.where(j > 0, 2.0, 1.0).to(dtype)
    return (w / w.sum()).sqrt()


def grid_states(mom: torch.Tensor, J: int, h: float, gamma: float) -> torch.Tensor:
    """``M`` in the basis (cos_0..cos_J, sin_1..sin_J) from (cos, sin) moments (..., 2, 2J + 1)."""
    c, d = mom[..., 0, :], mom[..., 1, :]
    i = torch.arange(J + 1)
    a, b = torch.meshgrid(i, i, indexing="ij")
    df, sg = (a - b).abs(), torch.sign(a - b).to(c.dtype)
    w = grid_weights(J, h, gamma, c.dtype)
    W = w[:, None] * w[None]
    CC, SS = (c[..., df] + c[..., a + b]) / 2 * W, (c[..., df] - c[..., a + b]) / 2 * W
    CS = (d[..., a + b] - sg * d[..., df]) / 2 * W  # cos(a x) sin(b x)
    return torch.cat([torch.cat([CC, CS[..., 1:]], -1), torch.cat([CS.mT[..., 1:, :], SS[..., 1:, 1:]], -1)], -2)


def local_sums(cfg, r: torch.Tensor, s: torch.Tensor, R: torch.Tensor, K: int, zeta: int) -> dict[str, torch.Tensor]:
    """Additive statistics, leading axes (K groups, C strata); ``n`` is the count."""
    r = r.double()
    cell = torch.nn.functional.one_hot(s.long(), K).to(r.dtype)[:, :, None] * R.to(r.dtype)[:, None, :]  # (n, K, C)
    out = {"n": cell.sum(0)}
    if cfg.qmi_features == "grid":
        phase = r[:, None] * (cfg.qmi_grid_step * torch.arange(2 * cfg.qmi_grid_size + 1, dtype=r.dtype))
        flat = cell.reshape(len(r), -1).T
        out["trig"] = torch.stack([flat @ phase.cos(), flat @ phase.sin()], 1).reshape(
            K, R.shape[1], 2, phase.shape[1])
    elif cfg.qmi_features == "rff":
        Z = features(r, cfg.rfm_dim // 2, cfg.kernel_gamma_f, zeta)
        if cfg.qmi_kind == "mmd":
            out["m"] = torch.einsum("nkc,nd->kcd", cell, Z)
        else:
            out["A"] = torch.stack([torch.stack([(Z * cell[:, k, c : c + 1]).T @ Z for c in range(R.shape[1])])
                                    for k in range(K)])
    else:
        raise ValueError(f"unknown qmi features {cfg.qmi_features!r}")
    return out


def objective(cfg, T: dict[str, torch.Tensor], w_y: torch.Tensor):
    """Global ``R = sum_y w_y I_y`` and the per-stratum ``I_y``; empty groups are dropped."""
    n, I_y = T["n"], []
    for c in range(n.shape[1]):
        present = n[:, c] > 0
        if int(present.sum()) < 2:
            I_y.append(torch.zeros((), dtype=n.dtype))
            continue
        nc = n[present, c]
        if cfg.qmi_kind == "mmd":
            if len(n) != 2:
                raise ValueError("qmi-kind='mmd' needs a binary sensitive attribute")
            if "trig" in T:
                w = grid_weights(cfg.qmi_grid_size, cfg.qmi_grid_step, cfg.kernel_gamma_f, n.dtype)
                m = (T["trig"][:, c, :, : len(w)] * w).flatten(1) / nc[:, None]
            else:
                m = T["m"][:, c] / nc[:, None]
            I_y.append(((m[0] - m[1]) ** 2).sum())
            continue
        if "trig" in T:
            Ms = grid_states(T["trig"][present, c] / nc[:, None, None], cfg.qmi_grid_size, cfg.qmi_grid_step, cfg.kernel_gamma_f)
        else:
            Ms = T["A"][present, c] / nc[:, None, None]
        D, e = Ms.shape[-1], cfg.qmi_depolarize
        if e > 0:
            Ms = (1.0 - e) * Ms + e * torch.eye(D, dtype=Ms.dtype) / D
        I_y.append(information(Ms, nc / nc.sum(), cfg.qmi_alpha, cfg.qmi_kind))
    I_y = torch.stack(I_y)
    return (w_y * I_y).sum(), I_y


# --------------------------------------------------------------------------
# Regulariser interface, called by the client and server apps
# --------------------------------------------------------------------------


def _local(cfg, model, X, s, y, num_groups, num_classes, zeta):
    if cfg.qmi_features == "rff" and cfg.rfm_dim % 2:
        raise ValueError("qmi uses paired sine/cosine features: rfm-dim must be even")
    scores = model(X).squeeze(-1)
    r = torch.sigmoid(scores) if cfg.fairness_output == "prob" else scores
    return local_sums(cfg, r, s, strata(y, cfg.qmi_conditioning, num_classes), num_groups, zeta)


def client_stats(cfg, model, X, s, y, num_groups, num_classes, zeta) -> dict[str, torch.Tensor]:
    """FAIR1: the client's additive statistics."""
    return _local(cfg, model, X, s, y, num_groups, num_classes, zeta)


def server_combine(cfg, stats: list[dict[str, torch.Tensor]]) -> tuple[dict, dict]:
    """Global penalty from the summed statistics, and the FAIR2 coefficients ``B = dI/dT``."""
    T = {k: sum(st[k] for st in stats).detach() for k in stats[0]}
    keys = [k for k in T if k != "n"]
    for k in keys:
        T[k].requires_grad_()
    w_y = label_weights(T["n"].sum(0), cfg.qmi_label_weights)
    with torch.enable_grad():
        R, I_y = objective(cfg, T, w_y)
        grads = torch.autograd.grad(R, [T[k] for k in keys]) if R.requires_grad else [torch.zeros_like(T[k]) for k in keys]
    info = {"qmi": float(R), "n": int(T["n"].sum())}
    if len(I_y) > 1:
        info.update({f"qmi_y{c}": float(v) for c, v in enumerate(I_y)})
    return {f"B_{k}": g for k, g in zip(keys, grads)}, info


def client_surrogate(cfg, model, X, s, y, num_groups, num_classes, zeta, broadcast) -> torch.Tensor:
    """FAIR2, local: ``<B, T_k(w)>``, whose gradients sum over clients to ``grad I``."""
    T = _local(cfg, model, X, s, y, num_groups, num_classes, zeta)
    return sum((broadcast[f"B_{k}"] * T[k]).sum() for k in T if k != "n")
