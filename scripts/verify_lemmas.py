"""Check the federated decompositions against their centralised definitions.

On a small synthetic problem, for the paper's KHSIC (one stratum) and for the
label-conditional extension (one stratum per label y), verifies:

  Lemma 1   sum_i M^{i,y} - n_y mu_{s,y} mu_{f,y}^T  ==  Z_{s,y}^T H_y Z_{f,y}   (Eq. 13)
  Theorem 2 sum_y w_y ||G_y||_F^2 / (n_y-1)^2  ~=  the exact kernel value        (Eq. 9)
  Lemma 2   sum_i sum_y c_y J_{Omega_{i,y}}^T G_y  ==  grad psi                   (Eq. 16)

and reports how far the literal reading of Eq. (15) lands from the exact
gradient.  Run in float64: the app itself uses float32, where the identities
hold only to ~1e-4 relative because the centralised reference cancels O(n)
terms against each other.

Run:  PYTHONPATH=. python scripts/verify_lemmas.py
"""

from __future__ import annotations

import torch

from kffl.fairness.khsic import (
    global_interaction,
    local_interaction,
    local_terms,
    psi_values,
    strata_onehot,
    stratum_scales,
    stratum_weights,
)
from kffl.fairness.rfm import RandomFeatureMap, derive_seed
from kffl.ml import build_model

DTYPE = torch.float64
N, D_IN, M_CLIENTS, D, K, GAMMA = 400, 6, 4, 32, 2, 0.5
ZETA, MODE = 12345, "n-minus-1-sq"

torch.manual_seed(0)
X = torch.randn(N, D_IN, dtype=DTYPE)
s = (torch.rand(N) < 0.4).long()
y = ((X[:, 0] + 0.5 * s + 0.5 * torch.randn(N)) > 0).float()  # labels correlated with s
s_enc = torch.nn.functional.one_hot(s, K).to(DTYPE)
shards = torch.chunk(torch.arange(N), M_CLIENTS)

model = build_model("logistic-regression", D_IN).to(DTYPE)
params = [p for _, p in model.named_parameters()]
phi_s = RandomFeatureMap(K, D, GAMMA, derive_seed(ZETA, "s")).to(DTYPE)
phi_f = RandomFeatureMap(1, D, GAMMA, derive_seed(ZETA, "f")).to(DTYPE)


def centred(Z: torch.Tensor) -> torch.Tensor:
    return Z - Z.mean(dim=0)  # H Z


def central_G(R: torch.Tensor) -> torch.Tensor:
    """``G_y = Z_{s,y}^T H_y Z_{f,y}`` from the pooled data, one stratum at a time."""
    Z_s, Z_f = phi_s(s_enc), phi_f(model(X))
    return torch.stack([centred(Z_s[R[:, c] > 0]).T @ Z_f[R[:, c] > 0] for c in range(R.shape[1])])


def central_psi(R: torch.Tensor, weights: str) -> torch.Tensor:
    n = R.sum(0)
    return (stratum_weights(n, weights) * psi_values(central_G(R), n, MODE)).sum()


def exact_psi(R: torch.Tensor, weights: str) -> torch.Tensor:
    """The n_y x n_y kernel form of Eq. (9) inside each stratum."""
    total, n = 0.0, R.sum(0)
    w = stratum_weights(n, weights)
    f = model(X)
    for c in range(R.shape[1]):
        idx = R[:, c] > 0
        K_s = torch.exp(-GAMMA * torch.cdist(s_enc[idx], s_enc[idx]) ** 2)
        K_f = torch.exp(-GAMMA * torch.cdist(f[idx], f[idx]) ** 2)
        H = torch.eye(int(n[c]), dtype=DTYPE) - 1.0 / n[c]
        total = total + w[c] * torch.trace(K_s @ H @ K_f @ H) / (n[c] - 1) ** 2
    return total


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


for conditioning, weights in (("none", "prevalence"), ("label", "prevalence"), ("label", "uniform")):
    print(f"--- khsic-conditioning={conditioning}  khsic-stratum-weights={weights}")
    R = strata_onehot(y, conditioning, 2).to(DTYPE)

    # -- Lemma 1 ------------------------------------------------------------
    terms = [local_terms(phi_s(s_enc[i]), phi_f(model(X[i])), R[i]) for i in shards]
    G, mu_s, mu_f, n = global_interaction(terms)
    err = rel_err(G.detach(), central_G(R).detach())
    print(f"Lemma 1     G_y federated vs centralised      rel err = {err:.2e}")
    assert err < 1e-10, "Lemma 1 failed"

    # -- Theorem 2: how well the D-dimensional RFM tracks the exact kernel ---
    with torch.no_grad():
        print(f"Theorem 2   psi exact = {float(exact_psi(R, weights)):.3e}   "
              f"psi via RFM (D={D}) = {float(central_psi(R, weights)):.3e}")

    # -- Lemma 2 ------------------------------------------------------------
    grad_ref = torch.autograd.grad(central_psi(R, weights), params)
    G_const, scale = G.detach(), stratum_scales(n, MODE, weights)
    for variant in ("exact", "paper-literal"):
        total = [torch.zeros_like(p) for p in params]
        for i in shards:
            local = local_terms(phi_s(s_enc[i]), phi_f(model(X[i])), R[i])
            Omega = local_interaction(  # Eq. (15)
                M=local.M, mu_s=mu_s.detach(), mu_f_local=local.mu_f,
                mu_f_global=mu_f.detach(), n_i=local.n, variant=variant,
            )
            # Eq. (16) with the stratum scales c_y applied on the client
            objective = (scale[:, None, None] * Omega * G_const).sum()
            for acc, gi in zip(total, torch.autograd.grad(objective, params)):
                acc += gi
        err = max(rel_err(a, b) for a, b in zip(total, grad_ref))
        print(f"Lemma 2     variant={variant:<14} rel err = {err:.2e}")
        if variant == "exact":
            assert err < 1e-10, "Lemma 2 (exact) failed"

# -- Sanity: a predictor that is a function of the label alone -----------------
R = strata_onehot(y, "label", 2).to(DTYPE)
Z_f = phi_f(3.0 * y.to(DTYPE).unsqueeze(-1) - 1.0)  # f(x) = 3y - 1
G_perfect, _, _, n = global_interaction([local_terms(phi_s(s_enc), Z_f, R)])
G_uncond, _, _, n1 = global_interaction([local_terms(phi_s(s_enc), Z_f, torch.ones(N, 1, dtype=DTYPE))])
print("--- predictor f = 3y - 1 (depends on the label only)")
print(f"conditional psi = {float(psi_values(G_perfect, n, MODE).sum()):.2e}   "
      f"unconditional psi = {float(psi_values(G_uncond, n1, MODE).sum()):.2e}")
assert float(psi_values(G_perfect, n, MODE).sum()) < 1e-20

# -- Randomised CDF regulariser (kffl/fairness/cdf.py) -------------------------
from types import SimpleNamespace

from kffl.fairness import cdf
from kffl.fairness.metrics import equality_of_opportunity, false_positive_gap

cfg = SimpleNamespace(cdf_tau=0.5, cdf_bandwidth=0.05, cdf_beta=0.5, cdf_num_thresholds=8,
                      cdf_label_weights="uniform")
print(f"--- fairness-regularizer=cdf  (tau={cfg.cdf_tau}, h={cfg.cdf_bandwidth}, "
      f"beta={cfg.cdf_beta}, M={cfg.cdf_num_thresholds})")
with torch.no_grad():
    stats = [cdf.client_stats(cfg, model, X[i], s[i], y[i], 2, 2, ZETA) for i in shards]
broadcast, info = cdf.server_combine(cfg, stats)
total = [torch.zeros_like(p) for p in params]
for i in shards:
    surrogate = cdf.client_surrogate(cfg, model, X[i], s[i], y[i], 2, 2, ZETA, broadcast)
    for acc, gi in zip(total, torch.autograd.grad(surrogate, params)):
        acc += gi
T = cdf.thresholds(cfg.cdf_tau, cfg.cdf_num_thresholds, ZETA)
A, n_cell = cdf.local_sums(torch.sigmoid(model(X).squeeze(-1)), s, y, T, cfg.cdf_bandwidth, 2)
R = cdf.objective(A, n_cell, cdf.label_weights(n_cell.sum(0), "uniform"),
                  cdf.threshold_weights(cfg.cdf_beta, cfg.cdf_num_thresholds).to(DTYPE))[0]
err = max(rel_err(a, b) for a, b in zip(total, torch.autograd.grad(R, params)))
print(f"gradient    sum_i grad(b . A_i) vs grad R            rel err = {err:.2e}")
assert err < 1e-10, "cdf gradient failed"

# As h -> 0 the smoothed gaps at tau become the hard EO and FPR gaps.
hard = SimpleNamespace(**{**vars(cfg), "cdf_bandwidth": 1e-5, "cdf_beta": 0.0, "cdf_num_thresholds": 0})
with torch.no_grad():
    _, info = cdf.server_combine(hard, [cdf.client_stats(hard, model, X[i], s[i], y[i], 2, 2, ZETA) for i in shards])
    y_hat = (torch.sigmoid(model(X).squeeze(-1)) > 0.5).double().numpy()
eo, fpr = equality_of_opportunity(y_hat, y.numpy(), s.numpy()), false_positive_gap(y_hat, y.numpy(), s.numpy())
print(f"h -> 0      Delta_1(tau) = {info['cdf_delta_tau_y1']:+.4f}  vs EO  {eo:+.4f}   "
      f"Delta_0(tau) = {info['cdf_delta_tau_y0']:+.4f}  vs FPR gap {fpr:+.4f}")
# h = 1e-5 still gives partial weight to scores within ~1e-4 of tau
assert abs(info["cdf_delta_tau_y1"] - eo) < 1e-3 and abs(info["cdf_delta_tau_y0"] - fpr) < 1e-3

# -- Order-2 matrix-based Renyi MI (kffl/fairness/rmi.py) ---------------------
from kffl.fairness import rmi


def S2(K: torch.Tensor) -> torch.Tensor:  # order-2 matrix-based entropy of a PSD Gram matrix
    return -torch.log2((K**2).sum() / torch.trace(K) ** 2)


def vec_err(a, b) -> float:  # whole-gradient error: the bias gradient is exactly 0 (shift invariance)
    return float(torch.cat([x.flatten() for x in a]).sub(torch.cat([x.flatten() for x in b])).norm()
                 / torch.cat([x.flatten() for x in b]).norm())


for conditioning, weighting, kind in (("label", "sample", "plain"), ("label", "balanced", "plain"),
                                      ("none", "balanced", "plain"), ("label", "sample", "augmented")):
    cfg = SimpleNamespace(rfm_dim=32, kernel_gamma_f=GAMMA, fairness_output="logit", rmi_conditioning=conditioning,
                          rmi_label_weights="uniform", rmi_group_weighting=weighting, rmi_score_features=kind)
    print(f"--- fairness-regularizer=rmi  (rmi-conditioning={conditioning}, rmi-group-weighting={weighting}, "
          f"rmi-score-features={kind}, D=32)")
    with torch.no_grad():
        stats = [rmi.client_stats(cfg, model, X[i], s[i], y[i], 2, 2, ZETA) for i in shards]
        broadcast, info = rmi.server_combine(cfg, stats)
        Z = rmi.score_features(model(X).squeeze(-1), 16, GAMMA, ZETA, kind)
        for c in ((0, 1) if conditioning == "label" else (0,)):  # D x D form vs the (weighted) Gram definition
            idx = (y == c) if conditioning == "label" else torch.ones(N, dtype=torch.bool)
            v = torch.ones(int(idx.sum()), dtype=DTYPE) if weighting == "sample" else \
                1.0 / torch.bincount(s[idx], minlength=2).to(DTYPE)[s[idx]]
            W = v.sqrt()[:, None] * v.sqrt()[None, :]
            K_R, K_S = W * (Z[idx] @ Z[idx].T), W * (s[idx][:, None] == s[idx][None, :]).to(DTYPE)
            K_SR = K_S * (Z[idx] @ Z[idx].T)
            direct = S2(K_S) + S2(K_R) - S2(K_SR)
            print(f"I_y{c}        D x D form = {info[f'rmi_y{c}']:+.6f}   n x n Gram form = {float(direct):+.6f}")
            assert abs(info[f"rmi_y{c}"] - float(direct)) < 1e-9
    total = [torch.zeros_like(p) for p in params]
    for i in shards:
        surrogate = rmi.client_surrogate(cfg, model, X[i], s[i], y[i], 2, 2, ZETA, broadcast)
        for acc, gi in zip(total, torch.autograd.grad(surrogate, params)):
            acc += gi
    A, n_cell = rmi.local_sums(rmi.score_features(model(X).squeeze(-1), 16, GAMMA, ZETA, kind), s,
                               rmi.strata(y, conditioning, 2))
    R = rmi.objective(A, n_cell, rmi.label_weights(n_cell.sum(0), "uniform"), weighting)[0]
    err = vec_err(total, torch.autograd.grad(R, params))
    print(f"gradient    sum_i grad <B, A_i> vs grad R             rel err = {err:.2e}")
    assert err < 1e-10, "rmi gradient failed"

# Imbalanced groups: 90% broad scores, 10% concentrated scores, a single label.
g = torch.Generator().manual_seed(1)
s_imb = (torch.arange(2000) < 200).long()  # group 1 is the 10% minority
r_imb = torch.where(s_imb == 1, 0.8 * torch.randn(2000, generator=g), 1.0 * torch.randn(2000, generator=g)).to(DTYPE)
A, n_cell = rmi.local_sums(rmi.features(r_imb, 512, 0.5, ZETA), s_imb, torch.ones(2000, 1, dtype=DTYPE))
w1 = torch.ones(1, dtype=DTYPE)
I_sample, I_bal = (float(rmi.objective(A, n_cell, w1, wt)[1][0]) for wt in ("sample", "balanced"))
print(f"imbalanced groups, different spreads:  I(sample) = {I_sample:+.4f}   I(balanced) = {I_bal:+.4f}")
assert I_sample < 0 < I_bal
A0, n0 = rmi.local_sums(rmi.features(torch.full((N,), 0.3, dtype=DTYPE), 16, GAMMA, ZETA), s, rmi.strata(y, "label", 2))
I0 = [float(v) for wt in ("sample", "balanced") for v in rmi.objective(A0, n0, rmi.label_weights(n0.sum(0), "uniform"), wt)[1]]
print(f"constant score: I_y = {[f'{v:.1e}' for v in I0]}")
assert max(abs(v) for v in I0) < 1e-9

# -- General matrix-based Renyi dependence (kffl/fairness/rmi_general.py) ------
from kffl.fairness import rmi_general as rg

base = dict(rfm_dim=16, kernel_gamma_f=GAMMA, kernel_gamma_s=1.0, fairness_output="logit",
            sensitive_encoding="one-hot", rmig_sensitive_dim=12, rmig_joint_dim=64, rmig_label_weights="uniform")
for kernel, joint, alpha, conditioning in (("equality", "tensor", 2.0, "label"), ("rbf", "tensor", 3.0, "none"),
                                           ("rbf", "direct", 1.5, "label"), ("equality", "tensor", 1.0, "none"),
                                           ("equality", "tensor", 1.0, "label"), ("rbf", "tensor", 1.0, "none")):
    cfg = SimpleNamespace(**base, rmig_sensitive_kernel=kernel, rmig_joint=joint, rmig_alpha=alpha,
                          rmig_conditioning=conditioning)
    print(f"--- fairness-regularizer=rmi-general  (sensitive={kernel}, joint={joint}, alpha={alpha:g}, "
          f"conditioning={conditioning})")
    with torch.no_grad():
        broadcast, info = rg.server_combine(cfg, [rg.client_stats(cfg, model, X[i], s[i], y[i], 2, 2, ZETA) for i in shards])
    total = [torch.zeros_like(p) for p in params]
    for i in shards:
        for acc, gi in zip(total, torch.autograd.grad(rg.client_surrogate(cfg, model, X[i], s[i], y[i], 2, 2, ZETA, broadcast), params)):
            acc += gi
    st = rg.client_stats(cfg, model, X, s, y, 2, 2, ZETA)  # pooled, under autograd
    R = rg.objective(st["C_S"], st["C_R"], st["C_SR"], st["n"], rg.label_weights(st["n"], "uniform"), alpha)[0]
    err = vec_err(total, torch.autograd.grad(R, params))
    print(f"gradient    sum_k grad(<B_R,C_R,k> + <B_SR,C_SR,k>) vs grad I   rel err = {err:.2e}   (I = {info['rmig']:+.5f})")
    assert err < 1e-8, "rmi-general gradient failed"

# Equality kernel + tensor features at order 2 is exactly rmi.py with sample weights.
Zr = rmi.features(model(X).squeeze(-1), 16, GAMMA, ZETA)
Ry, Vs = rmi.strata(y, "label", 2), torch.nn.functional.one_hot(s, 2).to(DTYPE)
A, n_cell = rmi.local_sums(Zr, s, Ry)
special = rmi.objective(A, n_cell, torch.ones(2, dtype=DTYPE), "sample")[1]
general = rg.objective(rg.second_moments(Vs, Ry), rg.second_moments(Zr, Ry),
                       rg.second_moments(rg.tensor_features(Vs, Zr), Ry), Ry.sum(0), torch.ones(2, dtype=DTYPE), 2.0)[1]
print(f"equality + tensor + alpha 2 = rmi.py (sample weights):  I_y {[f'{float(v):+.6f}' for v in general]} "
      f"vs {[f'{float(v):+.6f}' for v in special]}")
assert float((general - special).abs().max()) < 1e-12

# alpha = 1 with the equality kernel is the Holevo quantity H_1(sum pi_s rho_s) - sum pi_s H_1(rho_s).
def vn(C):  # von Neumann entropy (bits) of a trace-normalised D x D matrix
    p = torch.linalg.eigvalsh(C / torch.trace(C)).clamp(min=1e-300)
    return float(-(p * torch.log2(p)).sum())


Ry = rmi.strata(y, "label", 2)
general = rg.objective(rg.second_moments(Vs, Ry), rg.second_moments(Zr, Ry),
                       rg.second_moments(rg.tensor_features(Vs, Zr), Ry), Ry.sum(0), torch.ones(2, dtype=DTYPE), 1.0)[1]
for c in (0, 1):
    pi = torch.bincount(s[y == c], minlength=2).to(DTYPE) / int((y == c).sum())
    holevo = vn(A[0, c] + A[1, c]) - sum(float(pi[g]) * vn(A[g, c]) for g in (0, 1))
    print(f"alpha = 1, y={c}:  general I_1 = {float(general[c]):+.8f}   Holevo form = {holevo:+.8f}")
    assert abs(float(general[c]) - holevo) < 1e-9
# The imbalanced counterexample (sample weights): negative at alpha = 2, not at alpha = 1.
Zi, Vi, R1 = rmi.features(r_imb, 512, 0.5, ZETA), torch.nn.functional.one_hot(s_imb, 2).to(DTYPE), torch.ones(2000, 1, dtype=DTYPE)
for alpha in (1.0, 2.0):
    I = float(rg.objective(rg.second_moments(Vi, R1), rg.second_moments(Zi, R1),
                           rg.second_moments(rg.tensor_features(Vi, Zi), R1), R1.sum(0), torch.ones(1, dtype=DTYPE), alpha)[0])
    print(f"imbalanced groups, different spreads, equality kernel, sample weights:  I_{alpha:g} = {I:+.4f}")
    assert (I >= 0) if alpha == 1.0 else (I < 0)

# -- Cauchy-Schwarz divergence (kffl/fairness/cs.py) ---------------------------
from kffl.fairness import cs

for conditioning, offset in (("none", 1.0), ("label", 1.0), ("none", 3.0)):
    cfg = SimpleNamespace(rfm_dim=32, kernel_gamma_f=GAMMA, fairness_output="logit", cs_conditioning=conditioning,
                          cs_label_weights="uniform", cs_offset=offset)
    print(f"--- fairness-regularizer=cs  (cs-conditioning={conditioning}, cs-offset={offset:g}, D=32)")
    with torch.no_grad():
        broadcast, info = cs.server_combine(cfg, [cs.client_stats(cfg, model, X[i], s[i], y[i], 2, 2, ZETA) for i in shards])
        Zt = cs.anchored(rmi.features(model(X).squeeze(-1), 16, GAMMA, ZETA), offset)
        for c in ((0, 1) if conditioning == "label" else (0,)):  # mean-feature form vs the n x n kernel sums
            idx = (y == c) if conditioning == "label" else torch.ones(N, dtype=torch.bool)
            Kt, g0 = Zt[idx] @ Zt[idx].T, s[idx] == 0
            kk = lambda a, b: Kt[a][:, b].mean()
            direct = -torch.log(kk(g0, ~g0) ** 2 / (kk(g0, g0) * kk(~g0, ~g0)))
            assert float(Kt.min()) >= (offset - 1) / (offset + 1) - 1e-12, "anchored kernel went below its bound"
            got = info[f"cs_y{c}"] if conditioning == "label" else info["cs"]
            print(f"D_y{c}        mean-feature form = {got:+.6f}   kernel-sum form = {float(direct):+.6f}"
                  f"   min kernel = {float(Kt.min()):.3f}")
            assert abs(got - float(direct)) < 1e-10
    total = [torch.zeros_like(p) for p in params]
    for i in shards:
        for acc, gi in zip(total, torch.autograd.grad(cs.client_surrogate(cfg, model, X[i], s[i], y[i], 2, 2, ZETA, broadcast), params)):
            acc += gi
    T, n_cell = cs.local_sums(cs.anchored(rmi.features(model(X).squeeze(-1), 16, GAMMA, ZETA), offset), s,
                              rmi.strata(y, conditioning, 2))
    R = cs.objective(T, n_cell, rmi.label_weights(n_cell.sum(0), "uniform"))[0]
    err = vec_err(total, torch.autograd.grad(R, params))
    print(f"gradient    sum_k grad(b . T_k) vs grad R            rel err = {err:.2e}")
    assert err < 1e-10, "cs gradient failed"

# Nonnegativity where sample-weighted RMI went negative; zero for a constant score.
T, n_cell = cs.local_sums(cs.anchored(rmi.features(r_imb, 512, 0.5, ZETA), 1.0), s_imb, torch.ones(2000, 1, dtype=DTYPE))
D_imb = float(cs.objective(T, n_cell, w1)[0])
T0, n0 = cs.local_sums(cs.anchored(rmi.features(torch.full((N,), 0.3, dtype=DTYPE), 16, GAMMA, ZETA), 1.0), s,
                       torch.ones(N, 1, dtype=DTYPE))
D0 = float(cs.objective(T0, n0, w1)[0])
print(f"imbalanced groups, different spreads:  D_CS = {D_imb:+.4f}  (I(sample) = {I_sample:+.4f})   "
      f"constant score: D_CS = {D0:.1e}")
assert D_imb > 0 and abs(D0) < 1e-12

# -- Petz / sandwiched mutual information (kffl/fairness/qmi.py) ----------------
from kffl.fairness import qmi

print()
for feat in ("rff", "grid"):
    for kind, alpha, eps in (("mmd", 2.0, 0.0), ("sandwiched", 1.0, 0.0), ("sandwiched", 0.5, 0.0), ("sandwiched", 2.0, 0.0),
                             ("petz-min", 2.0, 0.0), ("petz", 2.0, 0.01)):
        for conditioning in ("none", "label"):
            cfg = SimpleNamespace(rfm_dim=10, kernel_gamma_f=GAMMA, fairness_output="logit", qmi_kind=kind, qmi_alpha=alpha,
                                  qmi_features=feat, qmi_grid_size=20, qmi_grid_step=0.2, qmi_depolarize=eps,
                                  qmi_conditioning=conditioning, qmi_label_weights="uniform")
            stats = [qmi.client_stats(cfg, model, X[i], s[i], y[i], 2, 2, ZETA) for i in shards]
            broadcast, info = qmi.server_combine(cfg, stats)
            total = [torch.zeros_like(q) for q in params]
            for i in shards:
                for acc, gi in zip(total, torch.autograd.grad(qmi.client_surrogate(cfg, model, X[i], s[i], y[i], 2, 2, ZETA, broadcast), params)):
                    acc += gi
            def value():  # centralised, from explicit features: independent of local_sums / grid_states
                r = model(X).squeeze(-1)
                if feat == "rff":
                    Z = rmi.features(r, 5, GAMMA, ZETA)
                else:
                    w = qmi.grid_weights(20, 0.2, GAMMA)
                    P = r[:, None] * 0.2 * torch.arange(21, dtype=DTYPE)
                    Z = torch.cat([P.cos() * w, (P.sin() * w)[:, 1:]], 1)
                tot = 0.0
                cells = [torch.ones(N, dtype=torch.bool)] if conditioning == "none" else [y == 0, y == 1]
                for m in cells:
                    g = [Z[m & (s == k)] for k in (0, 1)]
                    if kind == "mmd":
                        tot = tot + ((g[0].mean(0) - g[1].mean(0)) ** 2).sum() / len(cells)
                        continue
                    q = torch.tensor([len(x) for x in g], dtype=DTYPE)
                    Ms = torch.stack([x.T @ x / len(x) for x in g])
                    Ms = (1 - eps) * Ms + eps * torch.eye(Z.shape[1], dtype=DTYPE) / Z.shape[1]
                    tot = tot + qmi.information(Ms, q / q.sum(), alpha, kind) / len(cells)
                return tot
            ref = value()
            # finite differences: the centralised autograd shares _MatPow with the server, so check it independently
            base = [q.detach().clone() for q in params]
            gen = torch.Generator().manual_seed(1)
            u = [torch.randn(q.shape, generator=gen, dtype=DTYPE) for q in params]
            def at(e):
                with torch.no_grad():
                    for q, b, d in zip(params, base, u):
                        q.copy_(b + e * d)
                    return float(value())
            # alpha = 1/2 takes roots of eigenvalues near the rank threshold: steps much below 1e-4 only
            # measure rounding, so extrapolate from two larger ones (Richardson).
            d1, d2 = ((at(e) - at(-e)) / (2 * e) for e in (4e-4, 2e-4))
            fd = (4 * d2 - d1) / 3
            at(0.0)
            an = float(sum((g * d).sum() for g, d in zip(total, u)))
            cen = torch.autograd.grad(value(), params)
            err = vec_err(total, cen)
            print(f"--- qmi {feat:4s} {kind:10s} alpha={alpha:g} eps={eps:g} {conditioning:5s}  value err {abs(float(ref)-info['qmi']):.1e}  "
                  f"grad vs central {err:.1e}  vs finite diff {abs(fd - an) / abs(fd):.1e}")
            assert abs(float(ref) - info["qmi"]) < 1e-10 and err < 1e-6 and abs(fd - an) < 1e-4 * abs(fd), "qmi check failed"

print("\nOK")
