import numpy as np
import pytest

from thinfile import reject_inference as ri
from thinfile.simulate import SimConfig, simulate


@pytest.fixture(scope="module")
def data():
    return simulate(SimConfig(n_per_month=800, months=24, seed=3))


def test_outcomes_hidden_exactly_for_rejects(data):
    assert data.loc[~data["approved"], "observed_default"].isna().all()
    assert (data.loc[data["approved"], "observed_default"] == data.loc[data["approved"], "default"]).all()


def test_bureau_is_weak_for_thin_file_and_legacy_policy_rejects_them(data):
    from sklearn.metrics import roc_auc_score

    thin, thick = data[data["thin_file"]], data[~data["thin_file"]]
    assert roc_auc_score(thick["default"], -thick["bureau_score"]) > roc_auc_score(thin["default"], -thin["bureau_score"]) + 0.1
    assert thin["approved"].mean() < thick["approved"].mean() - 0.25


def test_selection_bias_shows_in_observed_bad_rate(data):
    assert data["observed_default"].mean() < data["default"].mean() * 0.7


def test_test_below_cutoff_has_known_approval_probability():
    d = simulate(SimConfig(n_per_month=800, months=6, seed=4, test_below_cutoff=0.05))
    tbc = d[d["test_below_cutoff"]]
    assert len(tbc) > 0 and (tbc["p_approve_legacy"] == 0.05).all()
    assert abs(tbc.shape[0] / (~(d["bureau_score"] >= SimConfig().legacy_cutoff)).sum() - 0.05) < 0.02


def test_unrecorded_judgement_changes_who_is_approved():
    a = simulate(SimConfig(n_per_month=800, months=6, seed=5))
    b = simulate(SimConfig(n_per_month=800, months=6, seed=5, underwriter_judgement=1.0))
    assert (a["approved"] != b["approved"]).mean() > 0.05
    assert (a["default"] == b["default"]).all()  # same people, same outcomes; only selection differs


def test_monotone_constraints_hold(data):
    model = ri.accepts_only(data)
    row = data[data["approved"]].iloc[[0] * 6].copy()
    row["nsf_12m"] = np.arange(6)
    p = model.predict(row)
    assert np.all(np.diff(p) >= -1e-12)  # more NSF events never lowers predicted risk


def test_fuzzy_augmentation_weights_are_valid(data):
    base = ri.accepts_only(data)
    m = ri.fuzzy_augment(data, base, inflation=1.5)
    assert np.all((m.predict(data) >= 0) & (m.predict(data) <= 1))
