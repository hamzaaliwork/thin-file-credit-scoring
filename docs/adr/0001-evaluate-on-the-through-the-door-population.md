# 0001: Evaluate reject inference on a simulated through-the-door population

Status: accepted

## Context
Reject inference corrects a model for applicants whose outcomes were never observed. On real
data those outcomes stay unobserved, so every method can only be validated on approved loans:
the biased sample it was meant to correct. Published comparisons therefore cannot tell the
methods apart, and practitioners pick one by convention.

## Decision
Simulate applicants with a known true outcome for everyone. Apply a legacy bureau-cutoff policy
to decide which outcomes are "observed". Score every method on all applicants in the later
months, at the legacy approval rate, by AUC, calibration (overall and thin-file), thin-file
inclusion and profit. Run two selection mechanisms: on recorded attributes only (MAR), and with
an unrecorded underwriter signal (MNAR). Repeat over 4 seeds.

## Consequences
The benchmark shows *when* each method helps. Under MAR, accepts-only is already near-optimal.
Under MNAR, IPW makes things worse and fuzzy augmentation matches the oracle. Dollar amounts are
artefacts of the simulation. The direction of each result follows from the selection mechanism,
which is the part that transfers.
