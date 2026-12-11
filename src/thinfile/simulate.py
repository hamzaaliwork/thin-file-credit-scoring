"""Applicants, a legacy bureau-only lending policy, and outcomes that only exist for approvals.

Why simulate: reject inference cannot be evaluated on real lending data, because the outcome of
a rejected applicant is never observed. Here every applicant has a true default outcome, so
each method can be scored on the *through-the-door* population a lender actually faces.

* Latent creditworthiness drives default.
* Bureau attributes are informative for thick-file applicants and nearly empty for thin-file
  ones (few or no tradelines): the bureau score barely separates thin-file good and bad risks.
* Consented cash-flow data (income stability, NSF events, rent/utility payment history,
  balance volatility) is informative for everyone. It was collected but unused by the legacy
  policy.
* The legacy policy approves on bureau score (optionally plus unrecorded underwriter judgement),
  so thin-file applicants are mostly rejected and their repayment is never observed. Optionally,
  a small random share of below-cutoff applicants is approved anyway ("test below cutoff").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BUREAU = ["bureau_score", "tradelines", "months_on_file", "utilization", "delinq_24m", "inquiries_6m"]
CASHFLOW = ["income_stability", "nsf_12m", "rent_ontime_share", "utility_ontime_share", "balance_volatility",
            "avg_monthly_inflow"]
APPLICATION = ["loan_amount", "dti", "age"]


@dataclass
class SimConfig:
    n_per_month: int = 4000
    months: int = 24
    thin_share: float = 0.30
    legacy_cutoff: float = 640.0
    test_below_cutoff: float = 0.0     # share of below-cutoff applicants approved at random
    underwriter_judgement: float = 0.0  # weight of an UNRECORDED underwriter signal in approvals (0 = none)
    seed: int = 21


def simulate(cfg: SimConfig | None = None) -> pd.DataFrame:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_per_month * cfg.months
    z = rng.normal(0, 1, n)                              # latent creditworthiness
    thin = rng.random(n) < cfg.thin_share
    age = np.where(thin, rng.integers(19, 33, n), rng.integers(23, 75, n)).astype(float)

    tradelines = np.where(thin, rng.integers(0, 3, n), rng.integers(3, 25, n)).astype(float)
    months_on_file = np.where(thin, rng.integers(0, 18, n), rng.integers(24, 360, n)).astype(float)
    util = np.clip(0.45 - 0.15 * z + rng.normal(0, 0.15, n), 0, 1)
    delinq = rng.poisson(np.exp(-0.9 * z - 1.2))
    inquiries = rng.poisson(np.exp(-0.3 * z + 0.2))
    info = np.where(thin, 0.15, 1.0)                     # how much the bureau score knows about z
    bureau = 680 + 55 * (info * z + np.sqrt(1 - info**2) * rng.normal(0, 1, n)) - np.where(thin, 60, 0) \
        - 12 * delinq + rng.normal(0, 8, n)

    stab = np.clip(0.6 + 0.15 * z + rng.normal(0, 0.12, n), 0, 1)
    nsf = rng.poisson(np.exp(-0.8 * z - 0.4))
    rent = np.clip(0.88 + 0.07 * z + rng.normal(0, 0.06, n), 0, 1)
    utility = np.clip(0.9 + 0.05 * z + rng.normal(0, 0.06, n), 0, 1)
    vol = np.exp(rng.normal(-0.2 * z, 0.4, n))
    inflow = np.exp(rng.normal(8.2 + 0.2 * z, 0.35, n))

    loan = np.round(np.exp(rng.normal(8.7, 0.5, n)), -2)
    dti = np.clip(0.25 + loan / (inflow * 12) * 0.8 + rng.normal(0, 0.05, n), 0.02, 0.95)
    logit = -2.6 - 1.25 * z + 1.8 * (dti - 0.35) + 0.25 * np.log(loan / 6000)
    pd_true = 1 / (1 + np.exp(-logit))
    default = rng.random(n) < pd_true

    df = pd.DataFrame({
        "app_id": np.arange(n), "month": np.repeat(np.arange(cfg.months), cfg.n_per_month), "thin_file": thin,
        "bureau_score": bureau.round(), "tradelines": tradelines, "months_on_file": months_on_file,
        "utilization": util.round(3), "delinq_24m": delinq, "inquiries_6m": inquiries,
        "income_stability": stab.round(3), "nsf_12m": nsf, "rent_ontime_share": rent.round(3),
        "utility_ontime_share": utility.round(3), "balance_volatility": vol.round(3), "avg_monthly_inflow": inflow.round(0),
        "loan_amount": loan, "dti": dti.round(3), "age": age, "pd_true": pd_true, "default": default.astype(int),
    })
    # Selection on observables (judgement = 0): approval depends only on the recorded bureau score,
    # so outcomes are missing at random given the model's inputs. With judgement > 0, underwriters
    # also used information that was never recorded (an interview, documents, an override): outcomes
    # are then missing NOT at random, which is the case reject inference exists for.
    hidden = 0.8 * z + 0.6 * rng.normal(0, 1, n)
    approved = df["bureau_score"] + cfg.underwriter_judgement * 45 * hidden >= cfg.legacy_cutoff
    tbc = (~approved) & (rng.random(n) < cfg.test_below_cutoff)
    df["approved"] = approved | tbc
    df["test_below_cutoff"] = tbc
    df["observed_default"] = df["default"].where(df["approved"])     # NaN = outcome never observed
    df["p_approve_legacy"] = np.where(approved, 1.0, cfg.test_below_cutoff)
    return df
