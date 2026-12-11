"""Reject-inference methods: train a model on biased history (outcomes only for approvals).

Every method returns a fitted model. They all use the same features and LightGBM with the same
monotone constraints (more NSF events or delinquencies can never lower predicted risk), so only
the treatment of the unobserved rejects differs.

* ``accepts_only``  - train on approved applicants: what most teams do by default.
* ``ipw``           - weight approvals by 1 / P(approved | x). Fails when the legacy policy never
                      approves some x (positivity violation), as a hard bureau cutoff does.
* ``fuzzy_augment`` - score rejects with the accepts-only model, then add each reject twice
                      (bad with weight p*k, good with weight 1 - p*k); k > 1 encodes the prior
                      that rejects are riskier than their approved look-alikes.
* ``tbc_ipw``       - use a small randomised "test below cutoff" sample, whose approval
                      probability is known exactly, with inverse-probability weights.
* ``oracle``        - train on everyone's true outcome: the upper bound only a simulation shows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .simulate import APPLICATION, BUREAU, CASHFLOW

FEATURES = BUREAU + CASHFLOW + APPLICATION
MONOTONE = {"bureau_score": -1, "delinq_24m": 1, "utilization": 1, "nsf_12m": 1, "income_stability": -1,
            "rent_ontime_share": -1, "utility_ontime_share": -1, "dti": 1}
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100,
          "feature_fraction": 0.8, "verbose": -1, "num_threads": 8}


class Model:
    def __init__(self, booster=None, cols=FEATURES, linear=None):
        self.booster, self.cols, self.linear = booster, cols, linear

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.linear is not None:
            return self.linear.predict_proba(df[self.cols])[:, 1]
        return self.booster.predict(df[self.cols])


def _lgbm(df: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None, rounds: int = 400) -> Model:
    import lightgbm as lgb

    params = {**PARAMS, "monotone_constraints": [MONOTONE.get(c, 0) for c in FEATURES]}
    return Model(lgb.train(params, lgb.Dataset(df[FEATURES], y, weight=w), rounds))


def legacy_scorecard(hist: pd.DataFrame) -> Model:
    acc = hist[hist["approved"]]
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(acc[BUREAU], acc["observed_default"])
    return Model(cols=BUREAU, linear=lr)


def accepts_only(hist: pd.DataFrame) -> Model:
    acc = hist[hist["approved"]]
    return _lgbm(acc, acc["observed_default"].to_numpy())


def ipw(hist: pd.DataFrame, clip: float = 20.0) -> Model:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = clf.fit(hist[FEATURES], hist["approved"]).predict_proba(hist[FEATURES])[:, 1]
    acc = hist["approved"].to_numpy()
    w = np.clip(1 / np.maximum(p[acc], 1e-6), 1, clip)
    return _lgbm(hist[acc], hist.loc[acc, "observed_default"].to_numpy(), w)


def fuzzy_augment(hist: pd.DataFrame, base: Model, inflation: float = 1.5) -> Model:
    acc, rej = hist[hist["approved"]], hist[~hist["approved"]]
    p = np.clip(base.predict(rej) * inflation, 0, 1)
    X = pd.concat([acc, rej, rej], ignore_index=True)
    y = np.concatenate([acc["observed_default"].to_numpy(), np.ones(len(rej)), np.zeros(len(rej))])
    w = np.concatenate([np.ones(len(acc)), p, 1 - p])
    return _lgbm(X, y, w)


def tbc_ipw(hist: pd.DataFrame) -> Model:
    """Approved-on-score applicants weight 1; randomised below-cutoff approvals weight 1/rate."""
    acc = hist[hist["approved"]]
    w = 1 / acc["p_approve_legacy"].clip(lower=1e-6).to_numpy()
    return _lgbm(acc, acc["observed_default"].to_numpy(), w)


def oracle(hist: pd.DataFrame) -> Model:
    return _lgbm(hist, hist["default"].to_numpy())
