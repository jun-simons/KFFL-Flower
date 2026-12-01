"""Fairness regularisers and group-fairness metrics.

A regulariser module provides the three functions the apps call:

    client_stats(cfg, model, X, s, y, num_groups, num_classes, zeta)  -> dict    FAIR1, client
    server_combine(cfg, stats)                     -> (broadcast, info)          FAIR1, server
    client_surrogate(cfg, model, X, s, y, num_groups, num_classes, zeta, broadcast) -> scalar
                                                                                 FAIR2, client

The surrogate's gradients, summed over clients, must equal the gradient of the
global regulariser.
"""

from kffl.fairness import cdf, cs, khsic, metrics, qmi, rmi, rmi_general
from kffl.fairness.rfm import RandomFeatureMap, derive_seed

REGULARIZERS = {"khsic": khsic, "cdf": cdf, "rmi": rmi, "rmi-general": rmi_general, "cs": cs, "qmi": qmi}


def get_regularizer(name: str):
    try:
        return REGULARIZERS[name]
    except KeyError:
        raise ValueError(
            f"unknown fairness regularizer {name!r}; available: {sorted(REGULARIZERS)}"
        ) from None


__all__ = ["REGULARIZERS", "get_regularizer", "khsic", "cdf", "rmi", "rmi_general", "cs", "qmi", "metrics",
           "RandomFeatureMap", "derive_seed"]
