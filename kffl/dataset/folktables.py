"""FOLKTABLES ACSIncome (Ding et al., 2021) - binary income classification (not from the paper).

ACS PUMS person records, filtered as in the ``folktables`` ACSIncome task
(adult-style filter: AGEP > 16, PINCP > 100, WKHP > 0, PWGTP >= 1), with label
y = 1[PINCP > 50,000].  Each listed state is one client under ``partition="natural"``,
which gives a real (geographic) non-IID split instead of App. B.3's synthetic one.

Sensitive attributes (excluded from X when ``exclude-sensitive-from-features``):
    sex    Male -> 1, Female -> 0   (same sign convention as ADULT)
    race   White alone (RAC1P = 1) -> 1, everyone else -> 0

Options (``dataset-options``, e.g. ``"states=CA+TX+NY+FL,n-train=10000"``):
    states    '+'-separated postal codes, in client order (default CA+TX+NY+FL)
    year      ACS survey year, 1-Year horizon (default 2018)
    n-train   training rows sampled per state (default 10000)
    n-test    test rows sampled per state (default 5000)
    data-seed seed of the subsample (default 0); every run seed sees the same data

Assumptions (not fixed by folktables): OCCP and POBP are one-hot encoded (folktables
leaves them numeric, which suits trees, not logistic regression); the encoder and
scaler are fitted on the pooled training rows, as for ADULT.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from kffl.dataset.base import Dataset, Split

_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "folktables"

DEFAULTS = {"states": "CA+TX+NY+FL", "year": 2018, "n-train": 10000, "n-test": 5000, "data-seed": 0}
CONTINUOUS = ["AGEP", "WKHP"]
CATEGORICAL = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"]
SENSITIVE = {  # name -> (ACS column, encoder to {0, 1})
    "sex": ("SEX", lambda v: (v == 1).astype(np.int64)),
    "race": ("RAC1P", lambda v: (v == 1).astype(np.int64)),
}


def parse_options(options: str) -> dict:
    opts = dict(DEFAULTS)
    for item in filter(None, (x.strip() for x in options.split(","))):
        key, _, value = (t.strip() for t in item.partition("="))
        if key not in DEFAULTS:
            raise ValueError(f"folktables: unknown option {key!r}; available: {sorted(DEFAULTS)}")
        opts[key] = value.upper() if key == "states" else int(float(value))
    return opts


def _state_frame(state: str, year: int) -> pd.DataFrame:
    """ACSIncome-filtered rows of one state (downloads the PUMS csv on first use)."""
    from folktables import ACSDataSource
    from folktables.acs import adult_filter

    src = ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person", root_dir=str(_DATA_DIR))
    df = adult_filter(src.get_data(states=[state], download=True))
    return df[CONTINUOUS + CATEGORICAL + ["PINCP"]].reset_index(drop=True)


def load(sensitive_attribute: str = "sex", exclude_sensitive_from_features: bool = True, options: str = "") -> Dataset:
    if sensitive_attribute not in SENSITIVE:
        raise ValueError(f"folktables: unsupported sensitive attribute {sensitive_attribute!r}; choose from {sorted(SENSITIVE)}")
    opts = parse_options(options)
    states = opts["states"].split("+")
    tag = hashlib.sha1(f"{sorted(opts.items())}|{sensitive_attribute}|{exclude_sensitive_from_features}".encode()).hexdigest()[:10]
    cache = _DATA_DIR / f"acsincome_{tag}.npz"

    if cache.exists():
        z = np.load(cache)
        train = Split(z["Xtr"], z["str"], z["ytr"], client=z["ctr"])
        test = Split(z["Xte"], z["ste"], z["yte"], client=z["cte"])
    else:
        rng = np.random.default_rng(opts["data-seed"])
        parts = {"tr": [], "te": []}
        for c, st in enumerate(states):
            df = _state_frame(st, opts["year"])
            need = opts["n-train"] + opts["n-test"]
            if len(df) < need:
                raise ValueError(f"folktables: {st} has {len(df)} rows < n-train + n-test = {need}")
            idx = rng.permutation(len(df))
            parts["tr"].append(df.iloc[idx[: opts["n-train"]]].assign(_client=c))
            parts["te"].append(df.iloc[idx[opts["n-train"] : need]].assign(_client=c))
        df_tr, df_te = (pd.concat(parts[k], ignore_index=True) for k in ("tr", "te"))

        col, enc = SENSITIVE[sensitive_attribute]
        categorical = [x for x in CATEGORICAL if not (exclude_sensitive_from_features and x == col)]
        encoder = ColumnTransformer([
            ("num", StandardScaler(), CONTINUOUS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])
        X_tr = encoder.fit_transform(df_tr).astype(np.float32)
        X_te = encoder.transform(df_te).astype(np.float32)
        (s_tr, s_te), (y_tr, y_te), (c_tr, c_te) = (
            [enc(d[col].to_numpy()) for d in (df_tr, df_te)],
            [(d["PINCP"].to_numpy() > 50000).astype(np.float32) for d in (df_tr, df_te)],
            [d["_client"].to_numpy(np.int64) for d in (df_tr, df_te)],
        )
        train, test = Split(X_tr, s_tr, y_tr, client=c_tr), Split(X_te, s_te, y_te, client=c_te)
        np.savez_compressed(cache, Xtr=X_tr, str=s_tr, ytr=y_tr, ctr=c_tr, Xte=X_te, ste=s_te, yte=y_te, cte=c_te)

    return Dataset(name="folktables", task="classification", train=train, test=test,
                   num_features=int(train.X.shape[1]), num_groups=2, sensitive_attribute=sensitive_attribute)
