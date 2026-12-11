"""thinfile CLI: bench | train | serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="thinfile")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bench", help="reject-inference benchmark (two selection scenarios) -> reports/bench.json")
    t = sub.add_parser("train", help="train the serving model on biased history")
    t.add_argument("--method", choices=["accepts_only", "fuzzy_augment"], default="accepts_only")
    t.add_argument("--approval-rate", type=float, default=0.61)
    t.add_argument("--out", default="models")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8530)
    a = p.parse_args(argv)
    if a.cmd == "bench":
        from .bench import main as bench

        r = bench()
        print(json.dumps({sc: {m: v["profit_per_applicant"] for m, v in r[sc]["methods"].items()}
                          for sc in r if sc not in ("bench_seconds", "profit_across_seeds")}, indent=2))
    elif a.cmd == "train":
        import numpy as np

        from . import reject_inference as ri
        from .bench import HIST_MONTHS
        from .simulate import simulate

        data = simulate()
        hist = data[data["month"] < HIST_MONTHS]
        base = ri.accepts_only(hist)
        model = base if a.method == "accepts_only" else ri.fuzzy_augment(hist, base)
        max_pd = float(np.quantile(model.predict(hist), a.approval_rate))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        model.booster.save_model(str(out / "lightgbm.txt"))
        (out / "meta.json").write_text(json.dumps({"method": a.method, "max_pd": round(max_pd, 4),
                                                   "approval_rate_target": a.approval_rate}, indent=2))
        print(f"saved {a.method} model to {out} (approve if PD <= {max_pd:.4f})")
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("thinfile.api:app", host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
