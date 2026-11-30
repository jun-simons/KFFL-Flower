"""KFFL - Client Side (Algorithm 2).

Each global iteration inlcudes three rounds with messages coming to the client 

    query.fair1        -> Phi^i(w_t) = {M^i(w_t), mu_{s,i}, mu_{f,i}}   (Eqs. 14, 19, 20)
    query.fair2        -> g^i(w_t)   = J_{Omega_i}(w_t)^T G(w_t)        (Eqs. 15, 16)
    train.local_update -> w^i_{t+1}  = prox step on w_{t+1/2}           (Alg. 1, line 5)

``w_t`` and the shared RFM seed ``zeta`` arrive with FAIR1 and are cached in
``context.state`` for FAIR2, which keeps the downlink ``2|w| + D^2``
"""

from __future__ import annotations

from functools import lru_cache

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from kffl.config import KFFLConfig
from kffl.dataset import get_dataset, partition
from kffl.fairness import get_regularizer
from kffl.ml import build_loss, build_model, solve_local
from kffl.utils import record_to_state, state_to_record, tensors_to_record

app = ClientApp()


# --------------------------------------------------------------------------
# Local data and model
# --------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _load_partition(
    dataset: str,
    sensitive_attribute: str,
    exclude_sensitive: bool,
    options: str,
    scheme: str,
    seed: int,
    majority: float,
    mode: str,
    val_fraction: float,
    partition_id: int,
    num_partitions: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """The client's share of the training data (Appendix B.3)."""
    ds = get_dataset(dataset, sensitive_attribute, exclude_sensitive, options, val_fraction)
    if scheme == "natural" and ds.train.client is None:
        raise ValueError(f"partition='natural' needs a dataset with client ids; {dataset!r} has none")
    idx = partition(
        ds.train.client if scheme == "natural" else ds.train.partition_key,
        num_partitions=num_partitions,
        scheme=scheme,
        seed=seed,
        majority=majority,
        mode=mode,
    )[partition_id]
    local = ds.train.subset(idx)
    return (
        torch.from_numpy(local.X),
        torch.from_numpy(local.s),
        torch.from_numpy(local.y),
        ds.num_groups,
        ds.num_classes,
    )


def _setup(context: Context):
    """Config, a fresh model, and this client's local data"""
    cfg = KFFLConfig.from_run_config(context.run_config)
    X, s, y, num_groups, num_classes = _load_partition(
        cfg.dataset,
        cfg.sensitive_attribute,
        cfg.exclude_sensitive_from_features,
        cfg.dataset_options,
        cfg.partition,
        cfg.seed,
        cfg.non_iid_majority,
        cfg.non_iid_mode,
        cfg.val_fraction,
        int(context.node_config["partition-id"]),
        int(context.node_config["num-partitions"]),
    )
    model = build_model(cfg.model, X.shape[1])
    return cfg, model, X, s, y, num_groups, num_classes


# --------------------------------------------------------------------------
# FAIR1 (Algorithm 2, lines 1-4)
# --------------------------------------------------------------------------


@app.query("fair1")
def fair1(msg: Message, context: Context) -> Message:
    cfg, model, X, s, y, num_groups, num_classes = _setup(context)
    model.load_state_dict(record_to_state(msg.content["arrays"]))
    zeta = int(msg.content["config"]["zeta"])
    regulariser = get_regularizer(cfg.fairness_regularizer)

    with torch.no_grad():  # Phi^i(w_t): the regulariser's additive local statistics
        stats = regulariser.client_stats(cfg, model, X, s, y, num_groups, num_classes, zeta)

    # Cache w_t and zeta: FAIR2 needs both and the server does not resend them.
    context.state["w_t"] = msg.content["arrays"]
    context.state["fair"] = ConfigRecord({"zeta": zeta})

    return Message(content=RecordDict({"arrays": tensors_to_record(**stats)}), reply_to=msg)


# --------------------------------------------------------------------------
# FAIR2 (Algorithm 2, lines 5-8)
# --------------------------------------------------------------------------


@app.query("fair2")
def fair2(msg: Message, context: Context) -> Message:
    cfg, model, X, s, y, num_groups, num_classes = _setup(context)
    model.load_state_dict(record_to_state(context.state["w_t"]))
    zeta = int(context.state["fair"]["zeta"])
    regulariser = get_regularizer(cfg.fairness_regularizer)
    broadcast = record_to_state(msg.content["arrays"])

    # Algorithm 2 line 2 says to *store* the FAIR1 statistics, but a stored value
    # carries no graph, so the forward pass at w_t is replayed under autograd
    # (same seed zeta).  The surrogate is linear in the local statistics with
    # server-fixed coefficients, so its gradients summed over clients are the
    # gradient of the global regulariser (Lemma 2 for the KHSIC, Eq. 16).
    surrogate = regulariser.client_surrogate(
        cfg, model, X, s, y, num_groups, num_classes, zeta, broadcast
    )
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    grads = torch.autograd.grad(surrogate, params)

    return Message(
        content=RecordDict({"arrays": state_to_record(dict(zip(names, grads)))}),
        reply_to=msg,
    )


# --------------------------------------------------------------------------
# Local Update (Algorithm 2, lines 9-11)
# --------------------------------------------------------------------------


@app.train("local_update")
def local_update(msg: Message, context: Context) -> Message:
    cfg, model, X, s, y, _, _ = _setup(context)
    model.load_state_dict(record_to_state(msg.content["arrays"]))

    prox_mu = float(msg.content["config"]["prox_mu"])
    server_round = int(msg.content["config"]["round"])

    generator = torch.Generator().manual_seed(
        cfg.seed + 1000 * server_round + int(context.node_config["partition-id"])
    )
    loss = solve_local(  # Alg. 1, line 5
        model,
        X,
        y,
        build_loss(cfg.task),
        epochs=cfg.local_epochs,
        batch_size=cfg.batch_size,
        lr=cfg.local_lr,
        optimizer=cfg.local_optimizer,
        prox_mu=prox_mu,
        generator=generator,
    )

    return Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord(model.state_dict()),
                "metrics": MetricRecord({"n_i": int(X.shape[0]), "loss": loss}),
            }
        ),
        reply_to=msg,
    )
