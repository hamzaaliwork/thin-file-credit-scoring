# thin-file-credit-scoring

Scoring applicants with little or no credit history ("thin file") using consented cash-flow data: income stability, NSF events, rent and utility payment history, balance volatility. The hard part is not the model. It is that **the training data only has outcomes for people the old policy approved**, and the old policy rejected most thin-file applicants. This project compares reject-inference methods where they can be judged honestly: on the full through-the-door population, with every applicant's true outcome known.

## Why a simulation

On real lending data a rejected applicant's repayment is never observed, so no reject-inference method can be validated there. Every published comparison evaluates on approved loans, which is the biased sample the method was meant to fix.

`simulate.py` generates 96,000 applicants over 24 months. Latent creditworthiness drives default. Bureau attributes are informative for thick-file applicants and nearly empty for thin-file ones. Cash-flow attributes are informative for everyone.

The legacy policy approved on bureau score. It approved 61% overall and **33% of thin-file applicants**, even though thin-file applicants are not riskier on average (true default 11.7% vs 12.0% overall).

The selection mechanism has two settings:

1. **Selection on observables:** approval depended only on recorded bureau data (missing at random given x).
2. **Unrecorded underwriter judgement:** underwriters also used information that was never stored (missing not at random). Real books look like this.

Methods train on months 0–17 (outcomes only for approvals) and are scored on months 18–23 (all applicants, true outcomes). Each method approves at the legacy approval rate. Profit uses a 12% margin on good loans and 65% loss given default.

## Results (`reports/bench.json`, seed 21; means over seeds 21–24 in brackets)

**Selection on observables**

| method | AUC | AUC thin-file | predicted / actual default, thin-file | thin-file approved | profit / applicant |
|---|---|---|---|---|---|
| legacy policy (actual past decisions) | – | – | – | 33% | $257 [255] |
| legacy bureau scorecard (logistic, accepts) | 0.734 | 0.645 | 23.4% / 11.7% | 37% | $265 [268] |
| accepts-only LightGBM + cash-flow | 0.773 | 0.767 | 13.5% / 11.7% | 58% | $308 [310] |
| inverse-probability weighting | 0.774 | 0.768 | 13.8% / 11.7% | 58% | $308 [309] |
| fuzzy augmentation (k = 1.5) | 0.781 | 0.772 | 18.3% / 11.7% | 53% | **$310 [313]** |
| test-below-cutoff (3% random approvals) + IPW | 0.757 | 0.750 | 13.6% / 11.7% | 61% | $290 [292] |
| oracle (trained on everyone's truth) | 0.789 | 0.781 | 12.5% / 11.7% | 60% | $317 [320] |

**Unrecorded underwriter judgement**

| method | AUC | AUC thin-file | predicted / actual default, thin-file | thin-file approved | profit / applicant |
|---|---|---|---|---|---|
| legacy policy | – | – | – | 38% | $273 [278] |
| legacy bureau scorecard | 0.745 | 0.679 | 12.6% / 11.7% | 42% | $268 [276] |
| accepts-only | 0.775 | 0.764 | 12.7% / 11.7% | 56% | $294 [294] |
| inverse-probability weighting | 0.769 | 0.751 | 11.7% / 11.7% | 56% | $288 [285] |
| fuzzy augmentation (k = 1.5) | 0.784 | 0.776 | 17.6% / 11.7% | 52% | **$306 [304]** |
| test-below-cutoff + IPW | 0.754 | 0.747 | 12.6% / 11.7% | 56% | $271 [270] |
| oracle | 0.789 | 0.781 | 12.5% / 11.7% | 54% | $302 [304] |

### What I learned

1. **Most of the gain comes from cash-flow data, not from reject inference.** Going from the bureau scorecard to accepts-only LightGBM with cash-flow features adds $42 per applicant (observables) and $17–26 (judgement). It also raises thin-file approvals from 33–42% to 56–58% at the *same* overall approval rate. Reject inference adds $3–12 on top.
2. **With selection on observables, accepts-only is already close to the oracle.** When approval depends only on recorded x, P(default | x) is the same for approved and rejected applicants. Training on accepts is then unbiased wherever the data overlaps. The textbook reason for reject inference mostly does not apply. IPW changes nothing ($308 vs $308).
3. **Unrecorded judgement is where it matters, and where IPW backfires.** Approved applicants were better than their recorded attributes show, so accepts-only learns risk that is too low. IPW *loses* $7–8 per applicant against accepts-only, because its propensity model cannot see the judgement it is meant to correct for. Fuzzy augmentation encodes "rejects are riskier than they look" and matches the oracle ($304 vs $304 averaged over 4 seeds). It beats accepts-only in 4 of 4 seeds in both settings.
4. **Fuzzy augmentation ranks well and is miscalibrated.** It predicts 17.6–18.3% default for thin-file applicants who actually default at 11.7%. Use it to rank and set cutoffs. Do not use its PD for pricing or provisions without recalibrating on observed outcomes.
5. **A small random test-below-cutoff sample is an expensive way to get training data.**
   - Approving 3% of below-cutoff applicants cost **$270k–$322k** of losses over the history window.
   - The heavily weighted 780–891 loans then train a *worse* model than accepts-only (−$17 to −$23 per applicant): its variance outweighs its unbiasedness.
   - The sample is worth having to *measure* how wrong the main model is on rejects, not to train on.
6. **Monotone constraints help on rejects.** Unconstrained, the accepts-only model loses 0.011–0.016 AUC on the through-the-door population (seeds 21–23). It learns shapes that hold only inside the approved region. The constraints are there for adverse-action reasons (below), and they turn out to act as reject inference too.
7. **The legacy scorecard double-penalised thin files.** It predicts 23.4% default for thin-file applicants who default at 11.7%: no history was read as bad history.

## Adverse-action reasons

`POST /decision` returns PD, approve/decline and, for a decline, up to four principal reasons as ECOA / Regulation B requires. The reasons are the features with the largest positive TreeSHAP contribution, mapped to plain-language reason text.

- Monotone constraints in every model (more NSF events, delinquencies or higher DTI can never *lower* risk) guarantee a reason always points the right way.
- Age is a model input but is never cited as a reason. A production version would also need to show that older applicants are not scored down, as Regulation B requires for scoring systems that use age.

## Run it

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -e ".[dev]"
.venv/bin/thinfile bench                      # ~2 min, 2 settings x 4 seeds -> reports/bench.json
.venv/bin/thinfile train --method fuzzy_augment
.venv/bin/thinfile serve                      # :8530
.venv/bin/pytest
docker build -t thinfile . && docker run -p 8530:8530 -v $PWD/models:/models thinfile
```

## Layout

```
src/thinfile/
  simulate.py           applicants, legacy policy (+ optional judgement / test-below-cutoff), outcomes
  reject_inference.py   accepts-only, IPW, fuzzy augmentation, test-below-cutoff IPW, oracle
  bench.py              through-the-door evaluation -> reports/bench.json
  api.py / cli.py       decision service with adverse-action reasons, CLI
docs/adr/
```

## Limits

- Simulated data. The *direction* of each finding comes from the selection mechanism and should carry over. The dollar amounts will not.
- Fuzzy augmentation's k = 1.5 is a prior. On real data it has to be bounded by an experiment, which is the one good use of a test-below-cutoff sample.
- Fair-lending testing (disparate impact across protected classes) is not in scope here. Cash-flow data needs it before production.
