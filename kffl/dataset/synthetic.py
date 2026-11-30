"""SYNTHETIC - a controllable two-feature Gaussian task (not from the paper).

    s ~ Bernoulli(group-frac)                       sensitive group, s = 1 is the minority
    x1 ~ N(shift * s, 1),  x2 ~ N(0, 1)             x1 is a proxy for s, x2 is not
    y = 1[x1 + x2 + noise * eps > 0],  eps ~ N(0,1) label

The Bayes classifier uses x1, so it inherits a statistical-parity gap from the
shift; a fairer classifier leans on x2 instead.  ``noise`` sets how separable
the task is (small noise -> large logits), ``group-frac`` the group balance.

Options come from the ``dataset-options`` config string, e.g.
``"noise=0.1,group-frac=0.2"``; unspecified keys take the defaults below.  The
data are drawn from ``data-seed`` only, so every run seed sees the same data.
"""

from __future__ import annotations

import numpy as np

from kffl.dataset.base import Dataset, Split

DEFAULTS = {"noise": 0.3, "group-frac": 0.5, "shift": 1.0, "n-train": 10000, "n-test": 10000, "data-seed": 0}


def parse_options(options: str) -> dict:
    opts = dict(DEFAULTS)
    for item in filter(None, (x.strip() for x in options.split(","))):
        key, _, value = item.partition("=")
        if key.strip() not in DEFAULTS:
            raise ValueError(f"synthetic: unknown option {key!r}; available: {sorted(DEFAULTS)}")
        opts[key.strip()] = type(DEFAULTS[key.strip()])(float(value))
    return opts


def sample(n: int, opts: dict, rng: np.random.Generator) -> Split:
    s = (rng.random(n) < opts["group-frac"]).astype(np.int64)
    x1 = rng.normal(opts["shift"] * s, 1.0)
    x2 = rng.normal(0.0, 1.0, n)
    y = (x1 + x2 + opts["noise"] * rng.normal(size=n) > 0).astype(np.float32)
    return Split(X=np.stack([x1, x2], axis=1).astype(np.float32), s=s, y=y)


def load(sensitive_attribute: str = "s", exclude_sensitive_from_features: bool = True, options: str = "") -> Dataset:
    opts = parse_options(options)
    rng = np.random.default_rng(opts["data-seed"])
    train, test = sample(opts["n-train"], opts, rng), sample(opts["n-test"], opts, rng)
    if not exclude_sensitive_from_features:
        train, test = (Split(np.column_stack([d.X, d.s]).astype(np.float32), d.s, d.y) for d in (train, test))
    return Dataset(name="synthetic", task="classification", train=train, test=test,
                   num_features=train.X.shape[1], num_groups=2, sensitive_attribute="s")
