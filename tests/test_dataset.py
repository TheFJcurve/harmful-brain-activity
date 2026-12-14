import numpy as np
import pandas as pd

from eeg.dataset import (
    SHARPNESS,
    VOTE_COLS,
    confidence_weight,
    make_splits,
    vote_distribution,
)
from eeg.train import expand, kl_divergence


def fake_train(n_patients: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    patients = rng.integers(0, n_patients, size=5000)
    votes = rng.integers(0, 4, size=(5000, 6))
    votes[votes.sum(1) == 0, 5] = 1
    return pd.DataFrame(votes, columns=VOTE_COLS).assign(patient_id=patients)


def test_splits_are_disjoint_complete_and_stable():
    train = fake_train()
    splits = make_splits(train)
    assert splits["patient_id"].is_unique
    assert set(splits["patient_id"]) == set(train["patient_id"])
    shares = splits["split"].value_counts(normalize=True)
    assert abs(shares["train"] - 0.7) < 0.03 and abs(shares["val"] - 0.15) < 0.03
    pd.testing.assert_frame_equal(splits, make_splits(train))


def test_vote_distribution_rows_sum_to_one():
    assert np.allclose(vote_distribution(fake_train()[VOTE_COLS].to_numpy()).sum(axis=1), 1)


def test_kl_divergence():
    p = np.array([[1, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0]])
    assert kl_divergence(p, p) == 0
    assert np.isclose(kl_divergence(p[:1], np.full((1, 6), 1 / 6)), np.log(6))


def test_expand_keeps_each_rows_total_weight():
    p = vote_distribution(fake_train().head(50)[VOTE_COLS].to_numpy())
    x = pd.DataFrame(np.arange(50.0)[:, None], columns=["f"])
    ds = expand(x, p).construct()
    weights = pd.Series(ds.get_weight()).groupby(ds.data["f"].to_numpy()).sum()
    assert np.allclose(weights.to_numpy(), 1)


def test_confidence_weight_needs_many_votes_and_agreement():
    many_unanimous, few_unanimous, many_even_split, one_vote, many_clear_majority = range(5)
    votes = np.array(
        [
            [20, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0],
            [4, 4, 4, 4, 4, 4],
            [1, 0, 0, 0, 0, 0],
            [14, 6, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    w = confidence_weight(votes)
    assert np.isclose(w.mean(), 1)
    assert w[many_unanimous] > w[many_clear_majority] > w[few_unanimous] > w[one_vote]
    assert np.isclose(w[many_even_split], w.min())
    assert np.isclose(w[many_unanimous] / w[many_even_split], np.exp(SHARPNESS))


def test_expand_scales_rows_by_weight():
    p = vote_distribution(np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=float))
    x = pd.DataFrame({"f": [0.0, 1.0]})
    ds = expand(x, p, np.array([2.0, 0.5])).construct()
    totals = pd.Series(ds.get_weight()).groupby(ds.data["f"].to_numpy()).sum()
    assert np.allclose(totals.to_numpy(), [2.0, 0.5])
