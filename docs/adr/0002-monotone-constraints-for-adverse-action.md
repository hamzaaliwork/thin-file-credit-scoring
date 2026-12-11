# 0002: Monotone constraints on every model that produces adverse-action reasons

Status: accepted

## Context
ECOA / Regulation B requires the principal reasons for a decline. The reasons come from the
features with the largest positive TreeSHAP contribution. An unconstrained tree model can learn
that one more NSF event *lowers* risk in some region. A reason derived there would contradict
common sense and the lender's own policy.

## Decision
Every method trains LightGBM with the same monotone constraints:
- risk can only increase with delinquencies, NSF events, utilisation and DTI;
- risk can only decrease with bureau score, income stability and on-time rent and utility
  share.

Age is an input but is never returned as a reason. A test checks monotonicity on a grid.

## Consequences
The constraints do not cost accuracy here; they add it. Accepts-only, scored on all
evaluation-month applicants, gets AUC 0.773–0.777 constrained vs 0.762–0.765 unconstrained over
seeds 21–23 (+0.011 to +0.016). Trained on approvals only, an unconstrained model fits patterns
that hold inside the approved region and break outside it. The constraints stop that.
Adverse-action reasons always point the right way.
