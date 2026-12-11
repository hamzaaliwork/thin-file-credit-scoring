"""Reject-inference benchmark. Writes reports/bench.json.

History = months 0-17 (outcomes only where the legacy policy approved); evaluation = months
18-23, ALL applicants, true outcomes. Each method is scored on:

* ranking - AUC overall and on thin-file applicants;
* calibration - predicted vs actual default rate overall and on thin-file applicants (a model
  that under-predicts thin-file risk will lend into losses);
* the lending decision it implies at the legacy approval rate: bad rate, share of thin-file
  applicants approved (inclusion), and expected profit per applicant.

A second simulation approves 3% of below-cutoff applicants at random ("test below cutoff"); its
historical cost is reported next to the value it buys.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import reject_inference as ri
from .simulate import SimConfig, simulate

MARGIN, LGD = 0.12, 0.65   # net interest margin on a good loan, loss given default
HIST_MONTHS = 18


def profit(df: pd.DataFrame, approve: np.ndarray) -> float:
    a = df[approve]
    return float(((1 - a["default"]) * MARGIN * a["loan_amount"] - a["default"] * LGD * a["loan_amount"]).sum())


def evaluate(model: ri.Model, test: pd.DataFrame, approval_rate: float) -> dict[str, Any]:
    p = model.predict(test)
    thin = test["thin_file"].to_numpy()
    approve = p <= np.quantile(p, approval_rate)
    return {
        "auc": round(roc_auc_score(test["default"], p), 4),
        "auc_thin_file": round(roc_auc_score(test["default"][thin], p[thin]), 4),
        "predicted_default_rate": round(float(p.mean()), 4), "actual_default_rate": round(float(test["default"].mean()), 4),
        "predicted_default_rate_thin": round(float(p[thin].mean()), 4),
        "actual_default_rate_thin": round(float(test["default"][thin].mean()), 4),
        "bad_rate_of_approved": round(float(test["default"][approve].mean()), 4),
        "thin_file_approval_rate": round(float(approve[thin].mean()), 4),
        "profit_per_applicant": round(profit(test, approve) / len(test), 2),
    }


def scenario(seed: int, judgement: float) -> dict[str, Any]:
    data = simulate(SimConfig(seed=seed, underwriter_judgement=judgement))
    hist, test = data[data["month"] < HIST_MONTHS], data[data["month"] >= HIST_MONTHS]
    legacy_rate = float(hist["approved"].mean())
    legacy_approve = test["approved"].to_numpy()  # the legacy decision on the evaluation months
    out: dict[str, Any] = {
        "population": {"applicants": len(data), "history": len(hist), "evaluation": len(test),
                       "thin_file_share": round(float(data["thin_file"].mean()), 4),
                       "legacy_approval_rate": round(legacy_rate, 4),
                       "legacy_thin_file_approval": round(float(hist[hist["thin_file"]]["approved"].mean()), 4),
                       "observed_bad_rate_in_history": round(float(hist["observed_default"].mean()), 4),
                       "true_bad_rate_all_applicants": round(float(hist["default"].mean()), 4)},
        "legacy_policy_on_evaluation": {
            "bad_rate_of_approved": round(float(test["default"][legacy_approve].mean()), 4),
            "thin_file_approval_rate": round(float(legacy_approve[test["thin_file"].to_numpy()].mean()), 4),
            "profit_per_applicant": round(profit(test, legacy_approve) / len(test), 2)},
    }
    base = ri.accepts_only(hist)
    methods = {"legacy_bureau_scorecard": ri.legacy_scorecard(hist), "accepts_only": base, "ipw": ri.ipw(hist),
               "fuzzy_augmentation_k1.5": ri.fuzzy_augment(hist, base, 1.5), "oracle_full_truth": ri.oracle(hist)}
    out["methods"] = {name: evaluate(m, test, legacy_rate) for name, m in methods.items()}
    tbc = simulate(SimConfig(seed=seed, underwriter_judgement=judgement, test_below_cutoff=0.03))
    th = tbc[tbc["month"] < HIST_MONTHS]
    rows = th[th["test_below_cutoff"]]
    out["methods"]["test_below_cutoff_3pct_ipw"] = evaluate(ri.tbc_ipw(th), test, legacy_rate)
    out["test_below_cutoff_cost"] = {"loans_granted_below_cutoff": int(len(rows)),
                                     "their_bad_rate": round(float(rows["default"].mean()), 4),
                                     "net_profit_of_experiment": round(profit(rows, np.ones(len(rows), dtype=bool)), 0)}
    return out


SCENARIOS = {"selection_on_observables": 0.0, "selection_with_unrecorded_underwriter_judgement": 1.0}


def main(out: str = "reports/bench.json", seed: int = 21, extra_seeds: tuple[int, ...] = (22, 23, 24)) -> dict[str, Any]:
    t0 = time.perf_counter()
    report: dict[str, Any] = {name: scenario(seed, judgement=j) for name, j in SCENARIOS.items()}
    if extra_seeds:
        # profit per applicant across fresh simulations: are the method rankings stable?
        spread: dict[str, Any] = {}
        for name, j in SCENARIOS.items():
            runs = [report[name]] + [scenario(s, judgement=j) for s in extra_seeds]
            rows = [{**{m: v["profit_per_applicant"] for m, v in r["methods"].items()},
                     "legacy_policy": r["legacy_policy_on_evaluation"]["profit_per_applicant"]} for r in runs]
            spread[name] = {m: {"mean": round(float(np.mean([r[m] for r in rows])), 1),
                                "min": round(float(np.min([r[m] for r in rows])), 1),
                                "max": round(float(np.max([r[m] for r in rows])), 1)} for m in rows[0]}
            beats = [r["fuzzy_augmentation_k1.5"] > r["accepts_only"] for r in rows]
            spread[name]["fuzzy_beats_accepts_only"] = f"{sum(beats)}/{len(beats)}"
        report["profit_across_seeds"] = {"seeds": [seed, *extra_seeds], **spread}
    report["bench_seconds"] = round(time.perf_counter() - t0, 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2))
    return report
