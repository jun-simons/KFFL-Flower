"""Cauchy-Schwarz divergence regulariser (extension; notes/cauchy_schwartz.tex).

Not in the paper.  For score densities p_0, p_1 of the two sensitive groups,

    D_CS(p_0, p_1) = -log[ (int p_0 p_1)^2 / (int p_0^2  int p_1^2) ]  >= 0.

The density inner products are replaced by kernel mean-embedding inner products
with random features.  With unit-norm paired sine/cosine features z(r) and the
anchored map (the note's gamma, here ``cs-offset`` = c to avoid clashing with
the kernel bandwidth)

    z~(r) = [sqrt(c), z(r)] / sqrt(c + 1),   k~ = (c + z^T z') / (c + 1) >= (c - 1) / (c + 1),

the per-group means mu_{s,y} = T_{s,y} / n_{s,y}, T_{s,y} = sum_{i: S=s, Y=y} z~(r_i), give

    D_y = log ||mu_0||^2 + log ||mu_1||^2 - 2 log(mu_0^T mu_1),     R = sum_y w_y D_y.

D_y = -log cos^2 of the angle between mu_0 and mu_1, so D_y >= 0; the constant
first coordinate (the same sqrt(c / (c + 1)) for both groups) makes D_y = 0 iff
mu_0 = mu_1.  c = 1 is the note's [1, z] / sqrt(2) (positive in practice,
not strictly bounded away from 0); c > 1 bounds k~ away from 0.

Relation to KHSIC (unconditional, one-hot S): KHSIC ~ 2 pi_0^2 pi_1^2 ||m_0 - m_1||^2
with m_s the plain-feature means, while to first order
D ~ ||m_0 - m_1||^2 / (c + m_0^T m_1): the same embedding distance, without
the group-size factor and with a normaliser that only varies within [c, c + 1].

FAIR1 sends T (2, C, D + 1) and counts n (2, C): O(D) per group, against O(D^2) for rmi.
FAIR2 broadcasts b_{s,y} = (w_y / n_{s,y}) dD_y / dmu_{s,y}  (note, "FAIR2"), with
    dD_y / dmu_0 = 2 mu_0 / ||mu_0||^2 - 2 mu_1 / (mu_0^T mu_1),  and symmetrically.
"""

from __future__ import annotations

import math

import torch

from kffl.fairness.rmi import features, label_weights, strata


def anchored(Z: torch.Tensor, offset: float) -> torch.Tensor:
    """``z~ = [sqrt(c), z] / sqrt(c + 1)``: unit norm, inner products ``(c + z^T z') / (c + 1)``."""
    if offset < 1.0:
        raise ValueError("cs-offset must be >= 1 so that the kernel stays nonnegative")
    ones = torch.full((Z.shape[0], 1), math.sqrt(offset), dtype=Z.dtype)
    return torch.cat([ones, Z], dim=1) / math.sqrt(offset + 1.0)


def local_sums(Zt: torch.Tensor, s: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature sums ``T`` of shape (2, C, D + 1) and counts ``n`` of shape (2, C)."""
    S = torch.nn.functional.one_hot(s.long(), 2).to(Zt.dtype)
    R = R.to(Zt.dtype)
    return torch.einsum("nk,nc,nd->kcd", S, R, Zt), S.T @ R


def _means(T: torch.Tensor, n: torch.Tensor):
    mu = T / n.clamp(min=1.0)[..., None]
    a = (mu**2).sum(dim=-1)  # ||mu_{s,y}||^2, shape (2, C)
    c = (mu[0] * mu[1]).sum(dim=-1)  # mu_{0,y}^T mu_{1,y}, shape (C,)
    valid = (n > 0).all(dim=0) & (c > 0)  # a stratum needs both groups
    return mu, a, c, valid


def objective(T: torch.Tensor, n: torch.Tensor, w_y: torch.Tensor):
    """``R = sum_y w_y D_y`` and the per-label ``D_y`` (strata missing a group are skipped)."""
    _, a, c, valid = _means(T, n)
    tiny = torch.finfo(T.dtype).tiny
    D_y = torch.log(a[0].clamp(min=tiny)) + torch.log(a[1].clamp(min=tiny)) - 2.0 * torch.log(c.clamp(min=tiny))
    D_y = torch.where(valid, D_y, torch.zeros_like(D_y))
    return (w_y * D_y).sum(), D_y


# --------------------------------------------------------------------------
# Regulariser interface, called by the client and server apps
# --------------------------------------------------------------------------


def _local(cfg, model, X, s, y, num_groups, num_classes, zeta):
    if num_groups != 2:
        raise ValueError("the cs regulariser needs a binary sensitive attribute")
    if cfg.rfm_dim % 2:
        raise ValueError("cs uses paired sine/cosine features: rfm-dim must be even")
    scores = model(X).squeeze(-1)
    r = torch.sigmoid(scores) if cfg.fairness_output == "prob" else scores
    Zt = anchored(features(r, cfg.rfm_dim // 2, cfg.kernel_gamma_f, zeta), cfg.cs_offset)
    return local_sums(Zt, s, strata(y, cfg.cs_conditioning, num_classes))


def client_stats(cfg, model, X, s, y, num_groups, num_classes, zeta) -> dict[str, torch.Tensor]:
    """FAIR1: per-group, per-label feature sums ``T_{k,s,y}`` and counts ``n_{k,s,y}``."""
    T, n = _local(cfg, model, X, s, y, num_groups, num_classes, zeta)
    return {"T": T, "n": n}


def server_combine(cfg, stats: list[dict[str, torch.Tensor]]) -> tuple[dict, dict]:
    """``D_y`` from the global means, and ``b_{s,y} = (w_y / n_{s,y}) dD_y / dmu_{s,y}``."""
    T, n = sum(st["T"] for st in stats), sum(st["n"] for st in stats)
    w_y = label_weights(n.sum(dim=0), cfg.cs_label_weights).to(T.dtype)
    R, D_y = objective(T, n, w_y)
    mu, a, c, valid = _means(T, n)
    tiny = torch.finfo(T.dtype).tiny
    dD = 2.0 * mu / a.clamp(min=tiny)[..., None] - 2.0 * mu.flip(0) / c.clamp(min=tiny)[None, :, None]
    b = (w_y * valid.to(T.dtype))[None, :, None] * dD / n.clamp(min=1.0)[..., None]
    info = {"cs": float(R), "n": int(n.sum())}
    if len(D_y) > 1:
        info.update({f"cs_y{k}": float(v) for k, v in enumerate(D_y)})
    return {"b": b}, info


def client_surrogate(cfg, model, X, s, y, num_groups, num_classes, zeta, broadcast) -> torch.Tensor:
    """FAIR2: ``sum_{s,y} b_{s,y}^T T_{k,s,y}(w)``, whose gradient summed over clients is ``grad R``."""
    T, _ = _local(cfg, model, X, s, y, num_groups, num_classes, zeta)
    return (broadcast["b"] * T).sum()
