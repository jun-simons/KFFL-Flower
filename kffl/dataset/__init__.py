"""Dataset registry.  Add a loader here to make it selectable from config."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from kffl.dataset import adult, bank, compas, folktables, synthetic
from kffl.dataset.base import Dataset, Split
from kffl.dataset.partition import partition

LOADERS = {
    "adult": adult.load,
    "compas": compas.load,
    "bank": bank.load,
    "synthetic": synthetic.load,
    "folktables": folktables.load,
}


@lru_cache(maxsize=4)
def get_dataset(
    name: str,
    sensitive_attribute: str,
    exclude_sensitive_from_features: bool,
    options: str = "",
    val_fraction: float = 0.0,
) -> Dataset:
    """Load a dataset by config name (cached: clients share one process).

    ``options`` is the ``dataset-options`` string, passed only to loaders that
    take it (``synthetic``, ``folktables``)."""
    try:
        loader = LOADERS[name]
    except KeyError:
        raise ValueError(
            f"unknown dataset {name!r}; available: {sorted(LOADERS)}"
        ) from None
    kwargs = {"options": options} if options else {}
    ds = loader(
        sensitive_attribute=sensitive_attribute,
        exclude_sensitive_from_features=exclude_sensitive_from_features,
        **kwargs,
    )
    if val_fraction <= 0.0:
        return ds
    idx = np.random.default_rng(0).permutation(len(ds.train))  # same split for every run seed
    k = int(round(val_fraction * len(idx)))
    return replace(ds, train=ds.train.subset(np.sort(idx[k:])), val=ds.train.subset(np.sort(idx[:k])))


__all__ = ["Dataset", "Split", "get_dataset", "partition", "LOADERS"]
