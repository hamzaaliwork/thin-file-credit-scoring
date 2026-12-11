"""Underwriting service: application + bureau + consented cash-flow summary in, decision out.

A decline carries the principal reasons (ECOA / Regulation B adverse-action notices), taken from
the features that pushed this applicant's risk up the most (TreeSHAP). Monotone constraints
guarantee those reasons are directionally sensible: e.g. "more NSF events" can never appear as a
reason for a *lower* score.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .reject_inference import FEATURES

MODEL_DIR = Path(os.environ.get("THINFILE_MODEL_DIR", "models"))
REASONS = {
    "bureau_score": "Credit bureau score", "tradelines": "Limited credit history (number of accounts)",
    "months_on_file": "Length of credit history", "utilization": "Proportion of revolving balances to limits",
    "delinq_24m": "Delinquency in the last 24 months", "inquiries_6m": "Number of recent credit inquiries",
    "income_stability": "Irregular income deposits", "nsf_12m": "Insufficient-funds events in the last 12 months",
    "rent_ontime_share": "Rent payment history", "utility_ontime_share": "Utility payment history",
    "balance_volatility": "Volatile account balances", "avg_monthly_inflow": "Level of monthly deposits",
    "loan_amount": "Amount requested", "dti": "Debt-to-income ratio", "age": "Age of applicant",
}
NOT_A_REASON = {"age"}  # never cited as a reason for adverse action


class Application(BaseModel):
    bureau_score: float = Field(ge=300, le=900)
    tradelines: float = Field(ge=0)
    months_on_file: float = Field(ge=0)
    utilization: float = Field(ge=0, le=1)
    delinq_24m: float = Field(ge=0)
    inquiries_6m: float = Field(ge=0)
    income_stability: float = Field(ge=0, le=1)
    nsf_12m: float = Field(ge=0)
    rent_ontime_share: float = Field(ge=0, le=1)
    utility_ontime_share: float = Field(ge=0, le=1)
    balance_volatility: float = Field(ge=0)
    avg_monthly_inflow: float = Field(ge=0)
    loan_amount: float = Field(gt=0)
    dti: float = Field(ge=0, le=1)
    age: float = Field(ge=18, le=110)


@lru_cache(maxsize=1)
def _model():
    import lightgbm as lgb

    if not (MODEL_DIR / "meta.json").exists():
        raise HTTPException(503, f"no model in {MODEL_DIR}: run `thinfile train`")
    return lgb.Booster(model_file=str(MODEL_DIR / "lightgbm.txt")), json.loads((MODEL_DIR / "meta.json").read_text())


app = FastAPI(title="thin-file credit scoring", version="0.1.0")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "model_ready": (MODEL_DIR / "meta.json").exists()}


@app.post("/decision")
def decision(a: Application) -> dict:
    booster, meta = _model()
    X = pd.DataFrame([a.model_dump()])[FEATURES]
    pd_hat = float(booster.predict(X)[0])
    approve = pd_hat <= meta["max_pd"]
    out = {"probability_of_default": round(pd_hat, 4), "decision": "approve" if approve else "decline",
           "policy": {"max_pd": meta["max_pd"], "method": meta["method"]}}
    if not approve:
        contrib = booster.predict(X, pred_contrib=True)[0][:-1]
        order = [i for i in np.argsort(-contrib) if contrib[i] > 0 and FEATURES[i] not in NOT_A_REASON]
        out["adverse_action_reasons"] = [REASONS[FEATURES[i]] for i in order[:4]]
    return out
